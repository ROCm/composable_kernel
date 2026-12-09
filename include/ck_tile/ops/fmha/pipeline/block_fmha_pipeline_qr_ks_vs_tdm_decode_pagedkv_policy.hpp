// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/page_block_navigator.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_pingpong_policy.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_policy.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_areg_breg_creg_v2.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_areg_breg_creg_v2_custom_policy.hpp"
#include "ck_tile/ops/gemm/pipeline/tile_gemm_shape.hpp"
#include "ck_tile/ops/gemm/warp/warp_gemm_dispatcher.hpp"

namespace ck_tile {

// Policy of BlockFmhaPipelineQRKSVSTdmDecodePagedKV: the gemms, register layouts and LDS layout of
// split-KV decode on vectorized paged KV (see VectorizedKVPageNavigator), one page per K tile.
// Each warp's TDM box copies whole rows of a page into unpadded LDS, which keeps the page layout,
// and the reads go through that layout. V needs no transposed read: a page holds V token-minor.
struct BlockFmhaPipelineQRKSVSTdmDecodePagedKVPolicy
{
    template <typename Problem>
    using Page = VectorizedKVPageNavigator<typename Problem::KDataType,
                                           typename Problem::VDataType,
                                           Problem::BlockFmhaShape::kN0,
                                           Problem::BlockFmhaShape::kQKHeaddim>;

    // K and V keep the page layout in LDS: no TDM padding
    template <typename Problem>
    using LdsPaddingConfigK = detail::LdsPaddingConfig<false, 0, 0>;

    template <typename Problem>
    using LdsPaddingConfigV = detail::LdsPaddingConfig<false, 0, 0>;

    // Vector lengths of the kernel's global-memory views. Q is the type that is read (see
    // detail::q_input_data_t), at most what a thread holds of the tile.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentQ()
    {
        constexpr index_t kElemPerThread = Problem::BlockFmhaShape::kM0 *
                                           Problem::BlockFmhaShape::kSubQKHeaddim /
                                           Problem::kBlockSize;
        static_assert(0 < kElemPerThread);
        return min(kElemPerThread,
                   static_cast<index_t>(16 / sizeof(detail::q_input_data_t<Problem>)));
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentK()
    {
        return static_cast<index_t>(16 / sizeof(typename Problem::KDataType));
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentV()
    {
        return static_cast<index_t>(16 / sizeof(typename Problem::VDataType));
    }

    // the O partial of a split, as the PV gemm's result holds it
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetAlignmentOacc()
    {
        using WarpGemm = typename remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>::WarpGemm;
        return min(static_cast<index_t>(16 / sizeof(typename Problem::OaccDataType)),
                   static_cast<index_t>(WarpGemm::WarpGemmAttribute::Impl::kCM1PerLane));
    }

    // The cooperative QK gemm: Q (kM0 x kK0) in every warp, the warps on N.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetQKBlockGemm()
    {
        using Shape = typename Problem::BlockFmhaShape;
        using GemmProblem =
            BlockGemmProblem<typename Problem::QDataType,
                             typename Problem::KDataType,
                             typename Problem::SaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Shape::kM0, Shape::kN0, Shape::kK0>,
                                           typename Shape::Gemm0BlockWarps,
                                           typename Shape::Gemm0WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::QDataType,
                                            typename Problem::KDataType,
                                            typename Problem::SaccDataType,
                                            Shape::Gemm0WarpTile::at(number<0>{}),
                                            Shape::Gemm0WarpTile::at(number<1>{}),
                                            Shape::Gemm0WarpTile::at(number<2>{}),
                                            true>;

        using BlockGemmPolicy = BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::QDataType,
                                                                    typename Problem::KDataType,
                                                                    typename Problem::SaccDataType,
                                                                    typename Shape::Gemm0BlockWarps,
                                                                    WarpGemm,
                                                                    GemmLoopOrder::MNK>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    // The cooperative PV gemm: P (kM0 x kK1) in every warp, the warps on N (the head dim).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetPVBlockGemm()
    {
        using Shape = typename Problem::BlockFmhaShape;
        using GemmProblem =
            BlockGemmProblem<typename Problem::PDataType,
                             typename Problem::VDataType,
                             typename Problem::OaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Shape::kM0, Shape::kN1, Shape::kK1>,
                                           typename Shape::Gemm1BlockWarps,
                                           typename Shape::Gemm1WarpTile>>;

        using WarpGemm = WarpGemmDispatcher<typename Problem::PDataType,
                                            typename Problem::VDataType,
                                            typename Problem::OaccDataType,
                                            Shape::Gemm1WarpTile::at(number<0>{}),
                                            Shape::Gemm1WarpTile::at(number<1>{}),
                                            Shape::Gemm1WarpTile::at(number<2>{}),
                                            true,
                                            false,
                                            false,
                                            WGAttrNumAccessEnum::Default>;

        using BlockGemmPolicy = BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::PDataType,
                                                                    typename Problem::VDataType,
                                                                    typename Problem::OaccDataType,
                                                                    typename Shape::Gemm1BlockWarps,
                                                                    WarpGemm,
                                                                    GemmLoopOrder::KMN>;

        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    // An A operand (Rows x Cols) of a block gemm in registers, in the order the gemm consumes
    // it. MajorDim is the dimension a thread's buffer runs over first: 1 (M) or 2 (K).
    template <typename WarpGemm, typename BlockWarps, index_t Rows, index_t Cols, index_t MajorDim>
    CK_TILE_HOST_DEVICE static constexpr auto MakeARegTileDistribution()
    {
        constexpr index_t MWarp = BlockWarps::at(number<0>{});
        constexpr index_t NWarp = BlockWarps::at(number<1>{});

        constexpr index_t MIterPerWarp = Rows / (MWarp * WarpGemm::kM);
        constexpr index_t KIterPerWarp = Cols / WarpGemm::kK;

        constexpr auto outer_dstr_encoding =
            tile_distribution_encoding<sequence<NWarp>,
                                       tuple<sequence<MIterPerWarp, MWarp>, sequence<KIterPerWarp>>,
                                       tuple<sequence<1, 0>>,
                                       tuple<sequence<1, 0>>,
                                       sequence<MajorDim, 3 - MajorDim>,
                                       sequence<0, 0>>{};

        return make_static_tile_distribution(detail::make_embed_tile_distribution_encoding(
            outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{}));
    }

    // Q as the cooperative QK gemm's A operand; LoadQ fills it straight from global memory
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeQRegTileDistribution()
    {
        using Shape    = typename Problem::BlockFmhaShape;
        using WarpGemm = typename remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>::WarpGemm;
        return MakeARegTileDistribution<WarpGemm,
                                        typename Shape::Gemm0BlockWarps,
                                        Shape::kM0,
                                        Shape::kSubQKHeaddim,
                                        1>();
    }

    // P as the cooperative PV gemm's A operand
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakePRegTileDistribution()
    {
        using Shape    = typename Problem::BlockFmhaShape;
        using WarpGemm = typename remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>::WarpGemm;
        return MakeARegTileDistribution<WarpGemm,
                                        typename Shape::Gemm1BlockWarps,
                                        Shape::kM0,
                                        Shape::kN0,
                                        2>();
    }

    // K (kN0 x kK0) as the cooperative QK gemm's B operand, in the order the gemm consumes it
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKRegTileDistribution()
    {
        using Shape    = typename Problem::BlockFmhaShape;
        using WarpGemm = typename remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>::WarpGemm;

        constexpr index_t MWarp = Shape::Gemm0BlockWarps::at(number<0>{});
        constexpr index_t NWarp = Shape::Gemm0BlockWarps::at(number<1>{});

        constexpr index_t NIterPerWarp = Shape::kN0 / (NWarp * WarpGemm::kN);
        constexpr index_t KIterPerWarp = Shape::kK0 / WarpGemm::kK;

        constexpr auto outer_dstr_encoding =
            tile_distribution_encoding<sequence<MWarp>,
                                       tuple<sequence<NIterPerWarp, NWarp>, sequence<KIterPerWarp>>,
                                       tuple<sequence<0, 1>>,
                                       tuple<sequence<0, 1>>,
                                       sequence<1, 2>,
                                       sequence<0, 0>>{};

        return make_static_tile_distribution(detail::make_embed_tile_distribution_encoding(
            outer_dstr_encoding, typename WarpGemm::BWarpDstrEncoding{}));
    }

    // Rows x Cols of DataType in 16-byte packs of a row, a pack of every row after another
    // with one row of padding, so that the 16 rows a wave accesses at once fall on different
    // LDS banks.
    template <typename Problem, typename DataType>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRowPackLdsDescriptor()
    {
        constexpr index_t kMPerBlock = Problem::BlockFmhaShape::kM0;
        constexpr index_t kNPerBlock = Problem::BlockFmhaShape::kN0;
        constexpr index_t kNPack     = 16 / sizeof(DataType);

        constexpr auto desc_0 = make_naive_tensor_descriptor(
            make_tuple(number<kNPerBlock / kNPack>{}, number<kMPerBlock>{}, number<kNPack>{}),
            make_tuple(number<(kMPerBlock + 1) * kNPack>{}, number<kNPack>{}, number<1>{}),
            number<kNPack>{},
            number<1>{});

        return transform_tensor_descriptor(
            desc_0,
            make_tuple(
                make_pass_through_transform(number<kMPerBlock>{}),
                make_merge_transform(make_tuple(number<kNPerBlock / kNPack>{}, number<kNPack>{}))),
            make_tuple(sequence<1>{}, sequence<0, 2>{}),
            make_tuple(sequence<0>{}, sequence<1>{}));
    }

    // The keys of a page a gemm_0 warp reads, (d / X, key * X): every warp copies its own with
    // one TDM box (see VectorizedKVPageNavigator::make_k_keys_view) into a block of its own, so
    // K takes no barrier.
    template <typename Problem>
    static constexpr index_t kKeysPerWarp =
        Page<Problem>::kPageSize / (Problem::kBlockSize / get_warp_size());

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKWarpKeysDramTileDistribution()
    {
        using P                   = Page<Problem>;
        constexpr index_t warpNum = Problem::kBlockSize / get_warp_size();
        static_assert(Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{}) == warpNum);

        // the same box in every warp; the warps differ in the view they copy
        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<warpNum>,
                tuple<sequence<P::kKRows>, sequence<kKeysPerWarp<Problem> * P::kX>>,
                tuple<sequence<0>>,
                tuple<sequence<0>>,
                sequence<1, 2>,
                sequence<0, 0>>{},
            bool_constant<true>{});
    }

    // a warp's block
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKWarpKeysLdsBlockDescriptor()
    {
        using P = Page<Problem>;
        return MakeDenseLdsDescriptor<typename Problem::KDataType,
                                      P::kKRows,
                                      kKeysPerWarp<Problem> * P::kX>();
    }

    // the blocks of all warps, [warp][d / X][key of the warp][X], as K (key, d)
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKWarpKeysLdsReadDescriptor()
    {
        using P                   = Page<Problem>;
        constexpr index_t warpNum = Problem::kBlockSize / get_warp_size();
        constexpr index_t kKeys   = P::kPageSize / warpNum;

        constexpr auto desc = make_naive_tensor_descriptor(
            make_tuple(number<warpNum>{}, number<P::kKRows>{}, number<kKeys>{}, number<P::kX>{}),
            make_tuple(number<P::kKRows * kKeys * P::kX>{},
                       number<kKeys * P::kX>{},
                       number<P::kX>{},
                       number<1>{}),
            number<P::kX>{},
            number<1>{});
        return transform_tensor_descriptor(
            desc,
            make_tuple(make_merge_transform_v3_division_mod(
                           make_tuple(number<warpNum>{}, number<kKeys>{})),
                       make_merge_transform_v3_division_mod(
                           make_tuple(number<P::kKRows>{}, number<P::kX>{}))),
            make_tuple(sequence<0, 2>{}, sequence<1, 3>{}),
            make_tuple(sequence<0>{}, sequence<1>{}));
    }

    // Rows x Cols, each warp taking whole rows: one TDM box per warp
    template <typename Problem, index_t Rows, index_t Cols>
    CK_TILE_HOST_DEVICE static constexpr auto MakeWarpRowsDramTileDistribution()
    {
        constexpr index_t warpNum = Problem::kBlockSize / get_warp_size();
        static_assert(Rows % warpNum == 0);

        return make_static_tile_distribution(
            tile_distribution_encoding<sequence<>,
                                       tuple<sequence<warpNum, Rows / warpNum>, sequence<Cols>>,
                                       tuple<sequence<1>>,
                                       tuple<sequence<0>>,
                                       sequence<1, 2>,
                                       sequence<1, 0>>{},
            bool_constant<true>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVDramTileDistribution()
    {
        using P = Page<Problem>;
        return MakeWarpRowsDramTileDistribution<Problem, P::kVRows, P::kHeadDim * P::kX>();
    }

    // see VectorizedKVPageNavigator::make_v_tail_view: warp w copies the X tokens of rows
    // [w * kHeadDim, (w + 1) * kHeadDim), the same bytes as its row of the full V box
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVTailDramTileDistribution()
    {
        using P = Page<Problem>;
        static_assert(Problem::kBlockSize / get_warp_size() == P::kVRows);
        return MakeWarpRowsDramTileDistribution<Problem, P::kVRows * P::kHeadDim, P::kX>();
    }

    template <typename DataType, index_t Rows, index_t Cols>
    CK_TILE_HOST_DEVICE static constexpr auto MakeDenseLdsDescriptor()
    {
        constexpr index_t kX = 16 / sizeof(DataType);
        return make_naive_tensor_descriptor(make_tuple(number<Rows>{}, number<Cols>{}),
                                            make_tuple(number<Cols>{}, number<1>{}),
                                            number<kX>{},
                                            number<1>{});
    }

    // the TDM-written K / V buffers, a page each
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsBlockDescriptor()
    {
        using P = Page<Problem>;
        return MakeDenseLdsDescriptor<typename Problem::KDataType,
                                      P::kKRows,
                                      P::kPageSize * P::kX>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsBlockDescriptor()
    {
        using P = Page<Problem>;
        return MakeDenseLdsDescriptor<typename Problem::VDataType,
                                      P::kVRows,
                                      P::kHeadDim * P::kX>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVTailLdsBlockDescriptor()
    {
        using P = Page<Problem>;
        return MakeDenseLdsDescriptor<typename Problem::VDataType,
                                      P::kVRows * P::kHeadDim,
                                      P::kX>();
    }

    // (Inner, Outer * X) over [Outer][Inner][X]. A WMMA operand lane holds 8 consecutive k, which
    // stay inside one X block, so the reads keep the vector.
    template <index_t Outer, index_t Inner, index_t X>
    CK_TILE_HOST_DEVICE static constexpr auto MakePageReadDescriptor()
    {
        constexpr auto page =
            make_naive_tensor_descriptor(make_tuple(number<Outer>{}, number<Inner>{}, number<X>{}),
                                         make_tuple(number<Inner * X>{}, number<X>{}, number<1>{}),
                                         number<X>{},
                                         number<1>{});

        return transform_tensor_descriptor(
            page,
            make_tuple(
                make_pass_through_transform(number<Inner>{}),
                make_merge_transform_v3_division_mod(make_tuple(number<Outer>{}, number<X>{}))),
            make_tuple(sequence<1>{}, sequence<0, 2>{}),
            make_tuple(sequence<0>{}, sequence<1>{}));
    }

    // K as (token, d)
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKLdsReadDescriptor()
    {
        using P = Page<Problem>;
        return MakePageReadDescriptor<P::kKRows, P::kPageSize, P::kX>();
    }

    // V as (d, token)
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVLdsReadDescriptor()
    {
        using P = Page<Problem>;
        return MakePageReadDescriptor<P::kVRows, P::kHeadDim, P::kX>();
    }

    // The gemms of the wave-split loop: every warp runs the whole kM0 x kN0 x kK0 QK gemm and
    // the whole kM0 x kN1 x kK1 PV gemm on a tile of its own, so their tensors are warp tiles
    // (the same in every warp).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetQKWarpBlockGemm()
    {
        using Shape      = typename Problem::BlockFmhaShape;
        using BlockWarps = sequence<1, 1, 1>;
        using GemmProblem =
            BlockGemmProblem<typename Problem::QDataType,
                             typename Problem::KDataType,
                             typename Problem::SaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Shape::kM0, Shape::kN0, Shape::kK0>,
                                           BlockWarps,
                                           typename Shape::Gemm0WarpTile>,
                             Problem::kBlockSize / get_warp_size()>;
        using WarpGemm = typename remove_cvref_t<decltype(GetQKBlockGemm<Problem>())>::WarpGemm;
        using BlockGemmPolicy = BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::QDataType,
                                                                    typename Problem::KDataType,
                                                                    typename Problem::SaccDataType,
                                                                    BlockWarps,
                                                                    WarpGemm,
                                                                    GemmLoopOrder::MNK>;
        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto GetPVWarpBlockGemm()
    {
        using Shape      = typename Problem::BlockFmhaShape;
        using BlockWarps = sequence<1, 1, 1>;
        using GemmProblem =
            BlockGemmProblem<typename Problem::PDataType,
                             typename Problem::VDataType,
                             typename Problem::OaccDataType,
                             Problem::kBlockSize,
                             TileGemmShape<sequence<Shape::kM0, Shape::kN1, Shape::kK1>,
                                           BlockWarps,
                                           typename Shape::Gemm1WarpTile>,
                             Problem::kBlockSize / get_warp_size()>;
        using WarpGemm = typename remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>::WarpGemm;
        using BlockGemmPolicy = BlockGemmARegBRegCRegV2CustomPolicy<typename Problem::PDataType,
                                                                    typename Problem::VDataType,
                                                                    typename Problem::OaccDataType,
                                                                    BlockWarps,
                                                                    WarpGemm,
                                                                    GemmLoopOrder::KMN>;
        return BlockGemmARegBRegCRegV2<GemmProblem, BlockGemmPolicy>{};
    }

    // Rows x Cols as one TDM box, the same in every warp: the warps differ in the page they
    // copy and in where it lands.
    template <typename Problem, index_t Rows, index_t Cols>
    CK_TILE_HOST_DEVICE static constexpr auto MakeWarpWholeDramTileDistribution()
    {
        constexpr index_t warpNum = Problem::kBlockSize / get_warp_size();
        return make_static_tile_distribution(
            tile_distribution_encoding<sequence<warpNum>,
                                       tuple<sequence<Rows>, sequence<Cols>>,
                                       tuple<sequence<0>>,
                                       tuple<sequence<0>>,
                                       sequence<1, 2>,
                                       sequence<0, 0>>{},
            bool_constant<true>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeKWarpPageDramTileDistribution()
    {
        using P = Page<Problem>;
        return MakeWarpWholeDramTileDistribution<Problem, P::kKRows, P::kPageSize * P::kX>();
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVWarpPageDramTileDistribution()
    {
        using P = Page<Problem>;
        return MakeWarpWholeDramTileDistribution<Problem, P::kVRows, P::kHeadDim * P::kX>();
    }

    // To clear the tokens of a V page in LDS past the end of a tile: the X tokens (one 16-byte
    // vector) of every head dim of one token chunk, as 32-bit words, a lane of the warp with
    // its share of the head dims.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVChunkWordsLdsBlockDescriptor()
    {
        using P                  = Page<Problem>;
        constexpr index_t kWords = P::kX * sizeof(typename Problem::VDataType) / sizeof(uint32_t);
        return make_naive_tensor_descriptor(
            make_tuple(number<P::kVRows * P::kHeadDim>{}, number<kWords>{}),
            make_tuple(number<kWords>{}, number<1>{}),
            number<kWords>{},
            number<1>{});
    }

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVChunkWordsRegTileDistribution()
    {
        using P                  = Page<Problem>;
        constexpr index_t kWords = P::kX * sizeof(typename Problem::VDataType) / sizeof(uint32_t);
        static_assert(P::kHeadDim % get_warp_size() == 0);
        return make_static_tile_distribution(
            tile_distribution_encoding<
                sequence<>,
                tuple<sequence<P::kHeadDim / get_warp_size(), get_warp_size()>, sequence<kWords>>,
                tuple<sequence<1>>,
                tuple<sequence<1>>,
                sequence<1, 2>,
                sequence<0, 0>>{});
    }

    // A warp's O (kM0 x kN1) for the merge of the wave-split loop. A lane holds 16 bytes of a
    // row: a row is padded by 16 bytes, so that the rows a wave accesses at once spread over the
    // LDS banks (an unpadded row is a whole number of bank spans, and every row hits the same).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeOaccLdsBlockDescriptor()
    {
        using Shape            = typename Problem::BlockFmhaShape;
        constexpr index_t kVec = 16 / sizeof(typename Problem::OaccDataType);
        return make_naive_tensor_descriptor(make_tuple(number<Shape::kM0>{}, number<Shape::kN1>{}),
                                            make_tuple(number<Shape::kN1 + kVec>{}, number<1>{}),
                                            number<kVec>{},
                                            number<1>{});
    }

    // the PV gemm's B operand, read untransposed
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeVRegTileDistribution()
    {
        using PVBlockGemm = remove_cvref_t<decltype(GetPVBlockGemm<Problem>())>;
        return make_static_tile_distribution(
            decltype(PVBlockGemm::MakeBBlockDistributionEncode()){});
    }

    // P (kM0 x kN0), written in gemm_0's result layout and read as gemm_1's A operand
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakePLdsBlockDescriptor()
    {
        return MakeRowPackLdsDescriptor<Problem, typename Problem::PDataType>();
    }

    // The row statistics the gemm_0 warps exchange: (warp, row).
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRowPartialLdsDescriptor()
    {
        constexpr index_t kNWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});
        constexpr index_t kM0    = Problem::BlockFmhaShape::kM0;
        return make_naive_tensor_descriptor(make_tuple(number<kNWarp>{}, number<kM0>{}),
                                            make_tuple(number<kM0>{}, number<1>{}),
                                            number<1>{},
                                            number<1>{});
    }

    // A warp's own row of MakeRowPartialLdsDescriptor: lane = row, as in gemm_0's result, and
    // the two halves of a wave hold the same value.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRowPartialRegDistribution()
    {
        constexpr index_t kNWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});
        constexpr index_t kM0    = Problem::BlockFmhaShape::kM0;
        static_assert(get_warp_size() == 2 * kM0);

        return make_static_tile_distribution(
            tile_distribution_encoding<sequence<2>,
                                       tuple<sequence<kNWarp>, sequence<kM0, 1>>,
                                       tuple<sequence<1>, sequence<0, 2>>,
                                       tuple<sequence<0>, sequence<0, 0>>,
                                       sequence<2>,
                                       sequence<1>>{});
    }

    // Every warp's value of a lane's row.
    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr auto MakeRowPartialsRegDistribution()
    {
        constexpr index_t kNWarp = Problem::BlockFmhaShape::Gemm0BlockWarps::at(number<1>{});
        constexpr index_t kM0    = Problem::BlockFmhaShape::kM0;
        static_assert(get_warp_size() == 2 * kM0);

        return make_static_tile_distribution(
            tile_distribution_encoding<sequence<kNWarp, 2>,
                                       tuple<sequence<kNWarp>, sequence<kM0>>,
                                       tuple<sequence<0>, sequence<0, 2>>,
                                       tuple<sequence<0>, sequence<1, 0>>,
                                       sequence<1>,
                                       sequence<0>>{});
    }

    // The two main loops share one arena:
    // - cooperative: [K x kStages][V x kStages], a stage per tile of the loop.
    // - wave split: a block per warp, [K x kWaveStages][V x kWaveStages], which holds the
    //   warp's O for the merge at the end.
    // Behind them the region of P and the row partials. Q goes straight from global memory into
    // registers and takes no LDS.
    template <typename Problem>
    struct DecodeLdsLayout
    {
        static constexpr index_t kArenaAlignment  = 256;
        static constexpr index_t kRegionAlignment = 256;

        static constexpr index_t kStages     = 2;
        static constexpr index_t kWaveStages = 2;
        static constexpr index_t kNumWarps   = Problem::kBlockSize / get_warp_size();

        // a page of K and of V
        static constexpr index_t kKBytes =
            MakeKLdsBlockDescriptor<Problem>().get_element_space_size() *
            sizeof(typename Problem::KDataType);
        static constexpr index_t kVBytes =
            MakeVLdsBlockDescriptor<Problem>().get_element_space_size() *
            sizeof(typename Problem::VDataType);
        // The region P and the row partials share (the pipeline checks they fit): the size of
        // a kM0 x kN0 tile of scores in the layout of P.
        static constexpr index_t kSBytes =
            MakeRowPackLdsDescriptor<Problem, typename Problem::SaccDataType>()
                .get_element_space_size() *
            sizeof(typename Problem::SaccDataType);
        static constexpr index_t kSAlignment = 16;

        static constexpr index_t kKStride = integer_least_multiple(kKBytes, kRegionAlignment);
        static constexpr index_t kVStride = integer_least_multiple(kVBytes, kRegionAlignment);

        static constexpr index_t kK0Offset = 0;
        static constexpr index_t kV0Offset = kK0Offset + kStages * kKStride;

        static constexpr index_t kWaveBlockBytes = kWaveStages * (kKStride + kVStride);
        static constexpr index_t kWaveOffset     = 0;

        static constexpr index_t kSOffset = integer_least_multiple(
            max(kV0Offset + kStages * kVStride, kWaveOffset + kNumWarps * kWaveBlockBytes),
            max(kSAlignment, kRegionAlignment));
        static constexpr index_t kArenaBytes =
            integer_least_multiple(kSOffset + kSBytes, kArenaAlignment);
        // a CU has 320 KiB of LDS: two workgroups of the arena reside on it
        static_assert(2 * kArenaBytes <= 320 * 1024);
    };

    template <typename Problem>
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return DecodeLdsLayout<Problem>::kArenaBytes;
    }
};

} // namespace ck_tile
