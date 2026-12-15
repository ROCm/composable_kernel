// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <type_traits>
#include <utility>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_mx_areg_breg_creg_tdm.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_pipeline_ag_bg_cr_tdm_base_policy.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_mx_tdm_scheduled_codegen.hpp"

namespace ck_tile {

/// The block GEMM of MxGemmPipelineAgBgCrCompTDMScheduled: the compute part
/// BlockGemmMxARegBRegCRegTDM (BlockGemmARegBRegCRegV1 with PackMNIter, one K step per sub-tile)
/// on A and B tiles it reads itself from the pipeline's LDS buffers (A and B in shared memory, C
/// in registers).
///
/// The pipeline calls it per K step: LocalPrefetchA and LocalPrefetchB read a K step's A
/// fragments and scales and a range of its B fragments (LocalPrefetchScales and
/// LocalPrefetchARows the scales and a range of A rows alone), and Run issues a range of the
/// WMMAs of a range of B fragments, as V1's hot loop does: half B issues each half's WMMAs after
/// that half's reads, and GroupLdsReads a K step's WMMAs in L-order chunks. With RegisterScales
/// the pipeline hands LocalPrefetchA a K step's scale words, and LocalPrefetchA reads only the A
/// fragments from LDS (the scales have no LDS windows, reads or origins); each WMMA takes its A
/// and B repeats' words with the scale selectors of the lane halves holding them.
///
/// With PackMNIter, V1's M (N) index is (warp, repeat, atom row): the fragment order of the
/// policy's MakeLdsBlockDescriptor. The reads go through word windows whose distribution keeps
/// the register order of V1's warp encoding (one 16-byte read per K chunk; FP6 three 8-byte reads
/// per 24-byte chunk). The A and B tiles and the accumulators keep each repeat's fragment as its
/// warp tensor's words, one vector (FP6: three vectors of 4 words, see FragOf); element-wise
/// copies into byte thread buffers change the register allocation of the loop.
///
/// Policy is MxGemmPipelineAgBgCrCompTDMScheduledPolicy: the LDS layout and the read
/// distributions are its, and its GetRegisterScales picks the compute part's scale form. V1Policy
/// is the base policy's GetBlockGemmV1Policy.
template <typename Problem_, typename Policy_, typename V1Policy_>
struct BlockGemmMxAsmemBsmemCRegTDMScheduled
    : BlockGemmMxARegBRegCRegTDM<
          Problem_,
          MxGemmPipelineAgBgCrTDMBasePolicy,
          V1Policy_,
          remove_cvref_t<Policy_>::template GetRegisterScales<remove_cvref_t<Problem_>>()>
{
    using Core = BlockGemmMxARegBRegCRegTDM<
        Problem_,
        MxGemmPipelineAgBgCrTDMBasePolicy,
        V1Policy_,
        remove_cvref_t<Policy_>::template GetRegisterScales<remove_cvref_t<Problem_>>()>;
    using Problem     = remove_cvref_t<Problem_>;
    using Policy      = remove_cvref_t<Policy_>;
    using WarpGemm    = typename Core::WarpGemm;
    using AccTile     = typename Core::AccTile;
    using AFrag       = typename Core::AFrag;
    using BFrag       = typename Core::BFrag;
    using ATile       = typename Core::ATile;
    using BTile       = typename Core::BTile;
    using AScaleTile  = typename Core::AScaleTile;
    using BScaleTile  = typename Core::BScaleTile;
    using AScaleWords = typename Core::AScaleWords;
    using BScaleWords = typename Core::BScaleWords;
    template <index_t Words>
    using FragOf = typename Core::template FragOf<Words>;

    static constexpr index_t kRm          = Core::kRm;
    static constexpr index_t kRn          = Core::kRn;
    static constexpr bool kRegisterScales = Core::kRegisterScales;
    static constexpr index_t kStepBytes   = Policy::template GetStepBytes<Problem>();
    // Protects the reader's layout: the compute part adds no members, so the reader's windows and
    // origins are its only state.
    static_assert(std::is_empty_v<Core>, "comp_tdm_scheduled: the compute part holds no state");

    /// Wave 0's window on A's or B's fragment of one K step at repeat 0 of buffer 0. The wave
    /// stays out of the window's per-lane coordinate so that its offset remains scalar.
    template <bool IsA>
    CK_TILE_DEVICE static auto MakeLdsWindow(CK_TILE_LDS_ADDR uint8_t* smem)
    {
        constexpr index_t rows = Policy::template GetFragmentHalves<Problem, IsA>() * 16;
        const auto view        = make_tensor_view<address_space_enum::lds>(
            c_style_pointer_cast<int32_t*>(smem),
            Policy::template MakeLdsBlockDescriptor<Problem, IsA>());
        return make_tile_window(view,
                                make_tuple(number<rows>{}, number<kStepBytes / 4>{}),
                                make_multi_index(0, 0),
                                Policy::template MakeLdsReadDistribution<Problem, IsA>());
    }
    using ALdsWindow = decltype(MakeLdsWindow<true>(nullptr));
    using BLdsWindow = decltype(MakeLdsWindow<false>(nullptr));

    /// A wave's window on A's or B's scales of K step 0 in buffer 0.
    template <bool IsA>
    CK_TILE_DEVICE static auto MakeLdsScaleWindow(CK_TILE_LDS_ADDR uint8_t* smem, index_t wave)
    {
        constexpr index_t atom    = Policy::template GetAtom<Problem, IsA>();
        constexpr index_t repeats = IsA ? kRm : kRn;
        constexpr index_t lanes   = Policy::template GetScaleLanes<Problem, IsA>();
        const auto view           = make_tensor_view<address_space_enum::lds>(
            c_style_pointer_cast<int32_t*>(smem),
            Policy::template MakeLdsScaleDescriptor<Problem, IsA>());
        return make_tile_window(view,
                                make_tuple(number<1>{}, number<lanes>{}, number<repeats>{}),
                                make_multi_index(0, wave * atom, 0),
                                Policy::template MakeLdsScaleReadDistribution<Problem, IsA>());
    }
    /// A's or B's LDS scale window and the tile it reads (a K step's per-lane E8M0 words of the
    /// operand's repeats: element r is repeat r's); null_type with RegisterScales, whose scales
    /// never reach LDS, so neither the windows nor their descriptors are instantiated.
    template <bool IsA, bool InLds = !kRegisterScales>
    struct LdsScaleTypes
    {
        using Window = decltype(MakeLdsScaleWindow<IsA>(nullptr, 0));
        using Tile   = decltype(std::declval<const Window&>().load_with_offset(0));
    };
    template <bool IsA>
    struct LdsScaleTypes<IsA, false>
    {
        using Window = null_type;
        using Tile   = null_type;
    };
    using AScaleWindow = typename LdsScaleTypes<true>::Window;
    using BScaleWindow = typename LdsScaleTypes<false>::Window;
    // Protects ATile's scale members, the compute part's scale tiles: each is what the LDS scale
    // window loads.
    static_assert(kRegisterScales ||
                      (std::is_same_v<typename LdsScaleTypes<true>::Tile, AScaleTile> &&
                       std::is_same_v<typename LdsScaleTypes<false>::Tile, BScaleTile>),
                  "comp_tdm_scheduled: the LDS scale windows load the compute part's scale tiles");

    CK_TILE_DEVICE constexpr BlockGemmMxAsmemBsmemCRegTDMScheduled() = default;

    /// `smem` is the pipeline's LDS; the wave's M and N position are the pipeline's.
    CK_TILE_DEVICE
    BlockGemmMxAsmemBsmemCRegTDMScheduled(CK_TILE_LDS_ADDR uint8_t* smem_,
                                          index_t wave_m_,
                                          index_t wave_n_)
        : wave_m(wave_m_),
          wave_n(wave_n_),
          a_window(MakeLdsWindow<true>(smem_)),
          b_window(MakeLdsWindow<false>(smem_)),
          as_window(MakeScaleWindowMember<true>(smem_, wave_m_)),
          bs_window(MakeScaleWindowMember<false>(smem_, wave_n_))
    {
        static_for<0, kLdsBuffers, 1>{}([&](auto parity) {
            const index_t buffer = parity * kBufferStride;
            origins[0][parity]   = detail::opaque_scalar(FragmentOrigin<true>(buffer));
            origins[1][parity]   = detail::opaque_scalar(FragmentOrigin<false>(buffer));
            if constexpr(!kRegisterScales)
            {
                origins[2][parity] = detail::opaque_scalar(ScaleOrigin<true>(buffer));
                origins[3][parity] = detail::opaque_scalar(ScaleOrigin<false>(buffer));
            }
        });
    }

    /// A K step's scales and A fragments in LDS buffer `buffer` (a byte offset).
    CK_TILE_DEVICE ATile LocalPrefetchA(index_t buffer, index_t step) const
    {
        // Protects ATile's scale members: they are LDS scale tiles only without RegisterScales.
        static_assert(
            !kRegisterScales,
            "comp_tdm_scheduled: with RegisterScales the pipeline passes the scale words");
        ATile h;
        h.a_scales = LdsScales<true>(buffer, step);
        h.b_scales = LdsScales<false>(buffer, step);
        static_for<0, kRm, 1>{}([&](auto rm) { h.a[rm] = LdsFragment<true>(buffer, rm, step); });
        return h;
    }

    /// With RegisterScales, a K step's A fragments in LDS buffer `buffer` (a byte offset) and its
    /// scale words `a_scales` and `b_scales`, which the pipeline loads (ScaleRegisters).
    CK_TILE_DEVICE ATile LocalPrefetchA(index_t buffer,
                                        index_t step,
                                        const AScaleWords& a_scales,
                                        const BScaleWords& b_scales) const
    {
        // Protects ATile's scale members: they are words only with RegisterScales.
        static_assert(kRegisterScales, "comp_tdm_scheduled: scale words need RegisterScales");
        ATile h;
        h.a_scales = a_scales;
        h.b_scales = b_scales;
        static_for<0, kRm, 1>{}([&](auto rm) { h.a[rm] = LdsFragment<true>(buffer, rm, step); });
        return h;
    }

    /// B fragments First .. First + Count - 1 of a K step into b's repeats First ...
    template <index_t First, index_t Count>
    CK_TILE_DEVICE void LocalPrefetchB(BTile& b, index_t buffer, index_t step) const
    {
        static_for<First, First + Count, 1>{}(
            [&](auto rn) { b.b[rn] = LdsFragment<false>(buffer, rn, step); });
    }

    /// A K step's A and B scales into a.
    CK_TILE_DEVICE void LocalPrefetchScales(ATile& a, index_t buffer, index_t step) const
    {
        // Protects ATile's scale members: they are LDS scale tiles only without RegisterScales.
        static_assert(
            !kRegisterScales,
            "comp_tdm_scheduled: with RegisterScales the pipeline passes the scale words");
        a.a_scales = LdsScales<true>(buffer, step);
        a.b_scales = LdsScales<false>(buffer, step);
    }

    /// A rows First .. First + Count - 1 of a K step into a's repeats First ...
    template <index_t First, index_t Count>
    CK_TILE_DEVICE void LocalPrefetchARows(ATile& a, index_t buffer, index_t step) const
    {
        // Protects a.a[rm]: the rows are among the K step's kRm A rows.
        static_assert(0 <= First && 0 <= Count && First + Count <= kRm,
                      "comp_tdm_scheduled: the A rows are within the A repeats");
        static_for<First, First + Count, 1>{}(
            [&](auto rm) { a.a[rm] = LdsFragment<true>(buffer, rm, step); });
    }

    private:
    static constexpr index_t kBufferStride = Policy::template GetLdsBufferStride<Problem>();
    static constexpr index_t kLdsBuffers   = Policy::kLdsBuffers;

    /// The word offset, from a linear read window's, of the wave's repeat-0, K-step-0 fragment
    /// of A or B in LDS buffer `buffer` (a byte offset).
    template <bool IsA>
    CK_TILE_DEVICE index_t FragmentOrigin(index_t buffer) const
    {
        constexpr index_t atom    = Policy::template GetAtom<Problem, IsA>();
        constexpr index_t repeats = IsA ? kRm : kRn;
        constexpr index_t base    = Policy::template GetLdsOperand<Problem, IsA>().base / 4;
        constexpr index_t wave_words =
            Policy::template GetLdsRowOffset<Problem, IsA>(repeats * atom);
        return buffer / 4 + base + (IsA ? wave_m : wave_n) * wave_words;
    }

    /// A's or B's LDS scale window, or null_type with RegisterScales.
    template <bool IsA>
    CK_TILE_DEVICE static auto MakeScaleWindowMember(CK_TILE_LDS_ADDR uint8_t* smem, index_t wave)
    {
        if constexpr(kRegisterScales)
            return null_type{};
        else
            return MakeLdsScaleWindow<IsA>(smem, wave);
    }

    /// The word offset, from a linear scale window's, of K step 0's scales of A or B in LDS
    /// buffer `buffer`.
    template <bool IsA>
    CK_TILE_DEVICE static index_t ScaleOrigin(index_t buffer)
    {
        return buffer / 4 + Policy::template GetLdsOperand<Problem, IsA, true>().base / 4;
    }

    /// origins[i][parity] for the LDS buffer at byte offset `buffer` = parity * kBufferStride.
    CK_TILE_DEVICE index_t Origin(index_t i, index_t buffer) const
    {
        if constexpr(kLdsBuffers == 2)
            return buffer == 0 ? origins[i][0] : origins[i][1];
        else
            return buffer == 0               ? origins[i][0]
                   : buffer == kBufferStride ? origins[i][1]
                                             : origins[i][2];
    }

    /// A's or B's fragment of repeat r at K step `step`, as words. With linear reads the wave,
    /// buffer, repeat and step are a word offset from the window's; otherwise the window moves
    /// to the fragment's first row and the buffer and step are the offset.
    template <bool IsA>
    CK_TILE_DEVICE auto LdsFragment(index_t buffer, index_t r, index_t step) const
    {
        constexpr index_t atom    = Policy::template GetAtom<Problem, IsA>();
        constexpr index_t repeats = IsA ? kRm : kRn;
        constexpr index_t base    = Policy::template GetLdsOperand<Problem, IsA>().base / 4;
        const index_t wave_index  = IsA ? wave_m : wave_n;
        const auto& window        = [&]() -> const auto& {
            if constexpr(IsA)
                return a_window;
            else
                return b_window;
        }();
        const auto tile = [&] {
            if constexpr(Policy::template IsLdsReadLinear<Problem, IsA>())
            {
                constexpr auto repeat_offsets = [] {
                    array<index_t, repeats> offsets{};
                    for(index_t i = 0; i < repeats; ++i)
                        offsets[i] = Policy::template GetLdsRowOffset<Problem, IsA>(i * atom);
                    return offsets;
                }();
                return window.load_with_offset(Origin(IsA ? 0 : 1, buffer) + repeat_offsets[r] +
                                                   step * (kStepBytes / 4),
                                               number<-1>{},
                                               bool_constant<false>{});
            }
            else
            {
                auto moved = window;
                moved.set_window_origin(make_multi_index((wave_index * repeats + r) * atom, 0));
                return moved.load_with_offset(buffer / 4 + base + step * (kStepBytes / 4),
                                              number<-1>{},
                                              bool_constant<false>{});
            }
        }();
        using Frag = FragOf<decltype(tile)::get_thread_buffer_size()>;
        return tile.get_thread_buffer().template get_as<Frag>()[number<0>{}];
    }

    /// A's or B's per-lane E8M0 words of K step `step`. With linear reads the step is a word
    /// offset from the window's; otherwise the window moves to the step.
    template <bool IsA>
    CK_TILE_DEVICE auto LdsScales(index_t buffer, index_t step) const
    {
        constexpr auto op  = Policy::template GetLdsOperand<Problem, IsA, true>();
        const auto& window = [&]() -> const auto& {
            if constexpr(IsA)
                return as_window;
            else
                return bs_window;
        }();
        if constexpr(Policy::template IsLdsScaleReadLinear<Problem, IsA>())
        {
            constexpr index_t step_words =
                Policy::template MakeLdsScaleDescriptor<Problem, IsA>().calculate_offset(
                    make_multi_index(1, 0, 0));
            return window.load_with_offset(Origin(IsA ? 2 : 3, buffer) + step * step_words,
                                           number<-1>{},
                                           bool_constant<false>{});
        }
        else
        {
            constexpr index_t atom = Policy::template GetAtom<Problem, IsA>();
            auto moved             = window;
            moved.set_window_origin(make_multi_index(step, (IsA ? wave_m : wave_n) * atom, 0));
            return moved.load_with_offset(
                buffer / 4 + op.base / 4, number<-1>{}, bool_constant<false>{});
        }
    }

    index_t wave_m;
    index_t wave_n;
    /// Word origins of the linear reads, [A, B, A scales, B scales][buffer parity], from
    /// FragmentOrigin and ScaleOrigin (A and B alone with RegisterScales). Opaque, so that each
    /// operand and buffer keeps one address VGPR and the reads' remaining offsets fit the 16-bit
    /// DS immediate; folded into each read's constant, the offsets pass 64 KiB and every read
    /// holds its own address VGPR.
    index_t origins[kRegisterScales ? 2 : 4][kLdsBuffers];
    ALdsWindow a_window;
    BLdsWindow b_window;
    AScaleWindow as_window;
    BScaleWindow bs_window;
};

} // namespace ck_tile
