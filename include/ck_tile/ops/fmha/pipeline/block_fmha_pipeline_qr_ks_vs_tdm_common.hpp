// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_bias_enum.hpp"
#include "ck_tile/ops/reduce/block/block_reduce.hpp"

// What the qr_tdm family of pipelines (qr_tdm, qr_tdm_pingpong, qr_tdm_decode_pagedkv) share.

namespace ck_tile {

namespace detail {

// Optimization barriers for device code. The value passes through an empty inline asm that
// names the value as an in/out register operand: what comes out is, to the optimizer,
// unrelated to what went in, so nothing computed from the value is folded, hoisted or
// re-derived across the barrier, and the value sits in one register of the named class there.
// The value is unchanged: results do not depend on a barrier, only the shape of the generated
// code does.

// v through a vector register (a value per lane)
template <typename T>
CK_TILE_DEVICE void optimization_barrier_vgpr(T& v)
{
    asm volatile("" : "+v"(v));
}

// v through a scalar register (a wave-uniform value)
template <typename T>
CK_TILE_DEVICE void optimization_barrier_sgpr(T& v)
{
    asm volatile("" : "+s"(v));
}

// An empty use of v in a vector register: v stays live, in a register, up to here.
template <typename T>
CK_TILE_DEVICE void keep_alive_vgpr(const T& v)
{
    asm volatile("" : : "v"(v));
}

// Whether a row reduction over Tensor leaves one partial in each 16-lane half of a wave32.
template <typename Tensor>
inline constexpr bool qr_tdm_row_partials_pair_lane_halves_v = [] {
    using Dstr                 = typename Tensor::StaticTileDistribution;
    using Encode               = typename Dstr::DstrEncode;
    using Detail               = typename Encode::detail;
    constexpr index_t lane_dim = Dstr::get_num_of_dimension_p() - 1;
    index_t lane_reductions    = 0;
    bool supported             = true;
    static_for<0, Dstr::get_num_of_dimension_r(), 1>{}([&](auto r) {
        if constexpr(Detail::does_p_own_r_[lane_dim][r] && Encode::rs_lengths_[r] > 1)
        {
            ++lane_reductions;
            supported &=
                Encode::rs_lengths_[r] == 2 && Detail::ps_over_rs_derivative_[lane_dim][r] == 16;
        }
    });
    return supported && lane_reductions == 1;
}();

// Completes a row reduction across the lanes that hold partials of the same row. With one
// partial in each 16-lane half of a wave32 the halves swap the partials on VALU, which keeps a
// bpermute out of the LDS dependency queue; other layouts take block_tile_reduce_sync.
template <typename Tensor, typename ReduceFunc>
CK_TILE_DEVICE void qr_tdm_reduce_row_sync(Tensor& tensor, const ReduceFunc& reduce)
{
    if constexpr(qr_tdm_row_partials_pair_lane_halves_v<Tensor>)
    {
        using DataType = typename Tensor::DataType;

        static_assert(get_warp_size() == 32);
        static_assert(sizeof(DataType) == sizeof(int32_t));
        static_for<0, Tensor::get_thread_buffer_size(), 1>{}([&](auto i) {
            const auto local              = tensor.get_thread_buffer()[i];
            const auto remote             = bit_cast<DataType>(__builtin_amdgcn_permlanex16(
                0, bit_cast<int32_t>(local), 0x76543210, 0xfedcba98, false, true));
            tensor.get_thread_buffer()(i) = reduce(local, remote);
        });
    }
    else
    {
        block_tile_reduce_sync(tensor, reduce, bool_constant<false>{});
    }
}

// The resident blocks a CU of a qr_tdm tile by its head dim, score bias and query rows.
template <typename Problem>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_tile_block_per_cu()
{
    using Shape = typename Problem::BlockFmhaShape;
    if(Shape::kQKHeaddim <= 32)
        return 2;
    if(Shape::kQKHeaddim <= 64)
        return 3;
    if(Shape::kQKHeaddim <= 128)
        return Problem::BiasEnum == BlockAttentionBiasEnum::ELEMENTWISE_BIAS || Shape::kM0 >= 256
                   ? 1
                   : 2;
    return 1;
}

// The resident blocks a CU of a qr_tdm kernel: the problem's, or (-1) its tile's.
template <typename Problem>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_block_per_cu()
{
    return Problem::kBlockPerCu != -1 ? Problem::kBlockPerCu : qr_tdm_tile_block_per_cu<Problem>();
}

// The number of distributed indices sweep_tile_span visits in a span, and an index's position
// in the sweep order.
template <index_t... Ls>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_tile_span_size(tile_distributed_span<Ls...>)
{
    return (Ls * ... * index_t{1});
}

template <index_t... Ls, index_t... Is>
CK_TILE_HOST_DEVICE constexpr index_t qr_tdm_tile_span_position(tile_distributed_span<Ls...>,
                                                                tile_distributed_index<Is...>)
{
    index_t position = 0;
    ((position = position * Ls + Is), ...);
    return position;
}

} // namespace detail

} // namespace ck_tile
