// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_areg_breg_creg_v1.hpp"

namespace ck_tile {

/// The compute part of the gfx1250 MX TDM block GEMMs (comp_tdm_scheduled, comp_tdm_ring):
/// BlockGemmARegBRegCRegV1 (PackMNIter, one K step per sub-tile) on a K step's A and B fragments
/// and scales in registers (A, B and C in registers). It holds no state: the pipeline, or a block
/// GEMM that reads the fragments from its own LDS layout (BlockGemmMxAsmemBsmemCRegTDMScheduled),
/// fills ATile and BTile, and Run issues a range of the K step's WMMAs, as V1's hot loop does:
/// half B issues each half's WMMAs after that half's reads, and an L order (GetLOrderWmma) runs
/// a K step's WMMAs in chunks. With RegisterScales the scales are each lane's E8M0 words (the
/// policy's GetScaleWords) and each WMMA takes its A and B repeats' words with the scale selectors
/// of the lane halves holding them; otherwise they are tiles of one word per repeat in the
/// policy's MakeLdsScaleReadDistribution.
///
/// With PackMNIter, V1's M (N) index is (warp, repeat, atom row). The A and B tiles and the
/// accumulators keep each repeat's fragment as its warp tensor's words, one vector (FP6: three
/// vectors of 4 words, see FragOf); element-wise copies into byte thread buffers change the
/// register allocation of the loop.
///
/// Policy is MxGemmPipelineAgBgCrTDMBasePolicy (the repeats, the scale and C distributions, the L
/// order and the scale words); V1Policy is its GetBlockGemmV1Policy.
template <typename Problem_, typename Policy_, typename V1Policy_, bool RegisterScales_ = false>
struct BlockGemmMxARegBRegCRegTDM
    : BlockGemmARegBRegCRegV1<remove_cvref_t<Problem_>, remove_cvref_t<V1Policy_>>
{
    using Base      = BlockGemmARegBRegCRegV1<remove_cvref_t<Problem_>, remove_cvref_t<V1Policy_>>;
    using Problem   = remove_cvref_t<Problem_>;
    using Policy    = remove_cvref_t<Policy_>;
    using WarpGemm  = typename Base::WarpGemm;
    using ADataType = typename Base::ADataType;
    using BDataType = typename Base::BDataType;

    static constexpr index_t kRm          = Base::MIterPerWarp;
    static constexpr index_t kRn          = Base::NIterPerWarp;
    static constexpr bool kRegisterScales = RegisterScales_;
    static constexpr index_t kScaleWordsA = Policy::template GetScaleWords<Problem, true>();
    static constexpr index_t kScaleWordsB = Policy::template GetScaleWords<Problem, false>();
    // Protects Run's indexing: it takes V1's fragments in PackMNIter order (mIter, nIter) with one
    // K step per sub-tile, and issues the WMMAs itself rather than through V1's scheduler.
    static_assert(Base::PackMNIter && Base::KPerSubTile == 1 && !Base::UseDefaultScheduler,
                  "MX TDM block GEMM: V1 with PackMNIter, one K step per sub-tile");
    // Protects Run's register scale operands: the pipeline places the words by the policy's
    // repeats and Run picks them by V1's, so the counts must agree, and repeat r is word
    // r % words of lane half r / words, so each lane half holds half the repeats (one repeat:
    // both halves hold it) and the scale selector is 0 or 1.
    static_assert(!kRegisterScales || (kRm == Policy::template GetWaveRepeatM<Problem>() &&
                                       kRn == Policy::template GetWaveRepeatN<Problem>() &&
                                       (kRm == 1 || kRm == 2 * kScaleWordsA) &&
                                       (kRn == 1 || kRn == 2 * kScaleWordsB)),
                  "MX TDM block GEMM: RegisterScales splits each operand's repeats over the two "
                  "lane halves");

    /// The accumulators: V1's C block tile, in fragment order.
    using AccTile = decltype(Base::MakeCBlockTile());
    /// The C block tile of the epilogue: the accumulators' thread buffer, labelled with tile rows
    /// and columns.
    using CBlockTile = decltype(make_static_distributed_tensor<float>(
        Policy::template MakeCBlockTileDistribution<Problem>()));
    // Protects ToCBlockTile, which copies the accumulators' whole thread buffer into the C block
    // tile: both buffers hold the same values in the same order.
    static_assert(std::is_same_v<remove_cvref_t<decltype(AccTile{}.get_thread_buffer())>,
                                 remove_cvref_t<decltype(CBlockTile{}.get_thread_buffer())>>,
                  "MX TDM block GEMM: the C block tile holds the C fragments of every repeat");

    /// A's or B's scales of a K step, one E8M0 word per repeat (element r is repeat r's), in the
    /// distribution of the policy's MakeLdsScaleReadDistribution.
    using AScaleTile = static_distributed_tensor<
        int32_t,
        remove_cvref_t<decltype(Policy::template MakeLdsScaleReadDistribution<Problem, true>())>>;
    using BScaleTile = static_distributed_tensor<
        int32_t,
        remove_cvref_t<decltype(Policy::template MakeLdsScaleReadDistribution<Problem, false>())>>;
    /// With RegisterScales, a K step's per-lane E8M0 words of A's or B's repeats (the policy's
    /// GetScaleWords): element w is word w of the lane's half (the policy's GetScalePlace), the
    /// word of repeat w in lanes 0-15 and of repeat w + words in lanes 16-31 (of repeat 0 in both
    /// with one repeat).
    using AScaleWords = array<int32_t, kScaleWordsA>;
    using BScaleWords = array<int32_t, kScaleWordsB>;

    /// One repeat's A or B fragment of a K step, as the words of V1's warp tensor: one vector
    /// when the word count is a power of two, else vectors of 4 words (FP6's 12: an ext_vector of
    /// 12 words is 16 words long, so a 12-word thread buffer cannot be read or written as one).
    template <index_t Words>
    using FragOf = std::conditional_t<(Words & (Words - 1)) == 0,
                                      ext_vector_t<int32_t, Words>,
                                      array<ext_vector_t<int32_t, 4>, Words / 4>>;
    using AFrag  = FragOf<sizeof(typename WarpGemm::AWarpTensor) / 4>;
    using BFrag  = FragOf<sizeof(typename WarpGemm::BWarpTensor) / 4>;
    // Protects the whole-fragment copies (set_as and get_as of AFrag / BFrag in Run, and the
    // readers' fills: BlockGemmMxAsmemBsmemCRegTDMScheduled::LdsFragment, comp_tdm_ring's
    // Fragment): a fragment is exactly its warp tensor's words, so one copy moves all of them.
    static_assert(sizeof(AFrag) == sizeof(typename WarpGemm::AWarpTensor) &&
                      sizeof(BFrag) == sizeof(typename WarpGemm::BWarpTensor),
                  "MX TDM block GEMM: a fragment holds exactly its warp tensor's words");
    /// One WMMA's accumulators: slot mIter * kRn + nIter of the accumulators' thread buffer.
    using CVec = ext_vector_t<float, WarpGemm::CWarpTensor::get_thread_buffer_size()>;
    // Protects Run's accumulator slots mIter * kRn + nIter: the thread buffer is exactly one CVec
    // per WMMA of the K step.
    static_assert(AccTile::get_thread_buffer_size() == kRm * kRn * sizeof(CVec) / sizeof(float),
                  "MX TDM block GEMM: the accumulators are one C fragment per WMMA");
    /// A K step's A fragments and the A and B scales: as read from LDS, or the lane's words
    /// with RegisterScales.
    struct ATile
    {
        AFrag a[kRm];
        std::conditional_t<kRegisterScales, AScaleWords, AScaleTile> a_scales;
        std::conditional_t<kRegisterScales, BScaleWords, BScaleTile> b_scales;
    };
    /// A K step's B fragments: all of them, or two halves with half-B.
    struct BTile
    {
        BFrag b[kRn];
    };

    /// WMMAs [IssueBegin, IssueEnd) of the kRm x NCount WMMAs of B fragments [NFirst, NFirst +
    /// NCount): half-B order (rn outer, rm inner) with NOuter, else rm outer; with LOrder the
    /// policy's L order (GetLOrderWmma) of all kRn B fragments. The body is V1's scaled hot loop
    /// with the K step's scales; with RegisterScales each repeat takes the word and scale
    /// selector (OpSelA, OpSelB) of the policy's GetScalePlace.
    template <index_t NFirst,
              index_t NCount,
              bool NOuter,
              index_t IssueBegin,
              index_t IssueEnd,
              bool LOrder = false>
    CK_TILE_DEVICE void Run(AccTile& c, const ATile& a, const BTile& b) const
    {
        // Protects the static_for over the issue range: it stays within the kRm x NCount WMMAs.
        static_assert(0 <= IssueBegin && IssueBegin <= IssueEnd && IssueEnd <= kRm * NCount,
                      "MX TDM block GEMM: the WMMA range is within the B fragments' WMMAs");
        // Protects the L order's indices: they span every B fragment of the K step, in their own
        // order rather than NOuter's.
        static_assert(!LOrder || (NFirst == 0 && NCount == kRn && !NOuter),
                      "MX TDM block GEMM: the L order runs all B fragments");
        using AWarpTensor = typename WarpGemm::AWarpTensor;
        using BWarpTensor = typename WarpGemm::BWarpTensor;
        using CWarpTensor = typename WarpGemm::CWarpTensor;

        constexpr index_t AScaleTypeVal =
            ScaleDataTypeToEnum<typename Problem::AScaleDataType>::value;
        constexpr index_t BScaleTypeVal =
            ScaleDataTypeToEnum<typename Problem::BScaleDataType>::value;

        static_for<IssueBegin, IssueEnd, 1>{}([&](auto i) {
            constexpr index_t issued = decltype(i)::value;
            // In a constant expression ?: evaluates only the selected operand, so only the LOrder
            // instantiations evaluate the L order.
            constexpr index_t mIter = LOrder ? Policy::template GetLOrderWmma<Problem>(issued).m
                                             : (NOuter ? issued % kRm : issued / NCount);
            constexpr index_t nIter = LOrder ? Policy::template GetLOrderWmma<Problem>(issued).n
                                             : NFirst + (NOuter ? issued / kRm : issued % NCount);
            // Protects a.a[mIter], b.b[nIter] and accumulator slot mIter * kRn + nIter:
            // GetLOrderWmma returns {-1, -1} past the policy's repeats.
            static_assert(0 <= mIter && mIter < kRm && 0 <= nIter && nIter < kRn,
                          "MX TDM block GEMM: the WMMA's A row and B fragment are repeats of the "
                          "K step");

            AWarpTensor a_warp_tensor;
            a_warp_tensor.get_thread_buffer().template set_as<AFrag>(number<0>{}, a.a[mIter]);
            BWarpTensor b_warp_tensor;
            b_warp_tensor.get_thread_buffer().template set_as<BFrag>(number<0>{}, b.b[nIter]);
            auto& c_vec =
                c.get_thread_buffer().template get_as<CVec>()(number<mIter * kRn + nIter>{});
            CWarpTensor c_warp_tensor;
            c_warp_tensor.get_thread_buffer().template set_as<CVec>(number<0>{}, c_vec);

            if constexpr(kRegisterScales)
            {
                constexpr auto a_place = Policy::template GetScalePlace<Problem, true>(mIter);
                constexpr auto b_place = Policy::template GetScalePlace<Problem, false>(nIter);
                WarpGemm{}
                    .template operator()<AScaleDataType<AScaleTypeVal>,
                                         BScaleDataType<BScaleTypeVal>,
                                         OpSelA<a_place.half>,
                                         OpSelB<b_place.half>>(c_warp_tensor,
                                                               a_warp_tensor,
                                                               b_warp_tensor,
                                                               a.a_scales[a_place.word],
                                                               a.b_scales[b_place.word]);
            }
            else
            {
                WarpGemm{}.template
                operator()<AScaleDataType<AScaleTypeVal>, BScaleDataType<BScaleTypeVal>>(
                    c_warp_tensor,
                    a_warp_tensor,
                    b_warp_tensor,
                    a.a_scales.get_thread_buffer()[number<mIter>{}],
                    a.b_scales.get_thread_buffer()[number<nIter>{}]);
            }

            c_vec = c_warp_tensor.get_thread_buffer().template get_as<CVec>()[number<0>{}];
        });
    }

    /// The accumulators as the epilogue's C block tile: the same thread buffer, with V1's
    /// fragment-order rows and columns relabelled as tile rows and columns.
    CK_TILE_DEVICE static CBlockTile ToCBlockTile(const AccTile& acc)
    {
        CBlockTile c;
        c.get_thread_buffer() = acc.get_thread_buffer();
        return c;
    }
};

} // namespace ck_tile
