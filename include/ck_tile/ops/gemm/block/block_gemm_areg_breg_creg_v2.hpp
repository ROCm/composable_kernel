// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/gemm/block/block_gemm_areg_breg_creg_v2_custom_policy.hpp"

namespace ck_tile {

namespace detail {
// A block gemm policy's kKeepBFragments (0 where it has none).
template <typename Policy, typename = void>
struct block_gemm_keep_b_fragments : std::integral_constant<index_t, 0>
{
};
template <typename Policy>
struct block_gemm_keep_b_fragments<Policy, std::void_t<decltype(Policy::kKeepBFragments)>>
    : std::integral_constant<index_t, Policy::kKeepBFragments>
{
};
template <typename Policy>
inline constexpr index_t block_gemm_keep_b_fragments_v = block_gemm_keep_b_fragments<Policy>::value;

// optional policy layouts of BlockGemmARegBRegCRegV2 (BlockGemmARegBRegCRegV2CustomPolicy)
template <typename Policy, typename = void>
struct block_gemm_v2_k_warps
{
    static constexpr index_t value = 1;
};
template <typename Policy>
struct block_gemm_v2_k_warps<Policy, std::void_t<decltype(Policy::kKWarps)>>
{
    static constexpr index_t value = Policy::kKWarps;
};
template <typename Policy, typename = void>
struct block_gemm_v2_n_warp_major : bool_constant<false>
{
};
template <typename Policy>
struct block_gemm_v2_n_warp_major<Policy, std::void_t<decltype(Policy::kNWarpMajor)>>
    : bool_constant<Policy::kNWarpMajor>
{
};
} // namespace detail

// This BlockGemm enhanced the control over inst issue order
// A is block distributed tensor
// B is block distributed tensor
// C is block distributed tensor
template <typename Problem_, typename Policy_>
struct BlockGemmARegBRegCRegV2
{
    private:
    template <typename PipelineProblem_, typename GemmPolicy_>
    struct GemmTraits_
    {
        using Problem        = remove_cvref_t<PipelineProblem_>;
        using Policy         = remove_cvref_t<GemmPolicy_>;
        using ADataType      = remove_cvref_t<typename Problem::ADataType>;
        using BDataType      = remove_cvref_t<typename Problem::BDataType>;
        using CDataType      = remove_cvref_t<typename Problem::CDataType>;
        using BlockGemmShape = remove_cvref_t<typename Problem::BlockGemmShape>;

        static constexpr index_t kBlockSize = Problem::kBlockSize;

        static constexpr index_t MPerBlock = BlockGemmShape::kM;
        static constexpr index_t NPerBlock = BlockGemmShape::kN;
        static constexpr index_t KPerBlock = BlockGemmShape::kK;

        static constexpr auto config = Policy::template GetWarpGemmMWarpNWarp<Problem>();
        using WarpGemm               = remove_cvref_t<decltype(config.template at<0>())>;

        static constexpr index_t MWarp        = config.template at<1>();
        static constexpr index_t NWarp        = config.template at<2>();
        static constexpr index_t KWarp        = detail::block_gemm_v2_k_warps<Policy>::value;
        static constexpr bool kNWarpMajor     = detail::block_gemm_v2_n_warp_major<Policy>::value;
        static constexpr index_t MIterPerWarp = MPerBlock / (MWarp * WarpGemm::kM);
        static constexpr index_t NIterPerWarp = NPerBlock / (NWarp * WarpGemm::kN);
        static constexpr index_t KIterPerWarp = KPerBlock / (KWarp * WarpGemm::kK);
        // the block's warps past MWarp * NWarp * KWarp repeat the gemm (replicas, outermost).
        // A device translation unit's host pass takes the host's warp size, which need not
        // give the block as many warps (wave32 targets): it has no replicas, and only the
        // device pass checks the count.
        static constexpr index_t RWarp =
            max(index_t{1}, kBlockSize / get_warp_size() / (MWarp * NWarp * KWarp));
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(RWarp * MWarp * NWarp * KWarp * get_warp_size() == kBlockSize,
                      "the block's warps are whole replicas of the gemm's");
#endif

        static constexpr auto BlockGemmLoopOrder = Policy::BlockGemmLoopOrder;

        static constexpr index_t KPackA = WarpGemm::kKPerThread;
        static constexpr index_t KPackB = WarpGemm::kKPerThread;
    };

    public:
    using Problem = remove_cvref_t<Problem_>;
    using Policy  = remove_cvref_t<Policy_>;

    using Traits = GemmTraits_<Problem, Policy>;

    using WarpGemm                           = typename Traits::WarpGemm;
    using BlockGemmShape                     = typename Traits::BlockGemmShape;
    static constexpr auto BlockGemmLoopOrder = Traits::BlockGemmLoopOrder;

    using ADataType = remove_cvref_t<typename Traits::ADataType>;
    using BDataType = remove_cvref_t<typename Traits::BDataType>;
    using CDataType = remove_cvref_t<typename Traits::CDataType>;

    static constexpr index_t KIterPerWarp = Traits::KIterPerWarp;
    static constexpr index_t MIterPerWarp = Traits::MIterPerWarp;
    static constexpr index_t NIterPerWarp = Traits::NIterPerWarp;

    static constexpr index_t MWarp    = Traits::MWarp;
    static constexpr index_t NWarp    = Traits::NWarp;
    static constexpr index_t KWarp    = Traits::KWarp;
    static constexpr bool kNWarpMajor = Traits::kNWarpMajor;
    static constexpr index_t RWarp    = Traits::RWarp;
    // warps on K, replicas or N-major warps take the general layouts below; the others keep
    // the plain ones (other pipelines build those encodings themselves)
    static constexpr bool kGeneralWarps = KWarp > 1 || RWarp > 1 || kNWarpMajor;
    static constexpr bool kKMN          = Traits::BlockGemmLoopOrder == GemmLoopOrder::KMN;

    // The general layouts: a warp's id is (replica, m, n, k), outermost first. A repeats over
    // the warps on N (and replicas), B over the warps on M, C over the warps on K (each its
    // own K range's partial sum) and replicas.
    CK_TILE_DEVICE static constexpr auto MakeGeneralAEncode()
    {
        constexpr auto outer = tile_distribution_encoding<
            sequence<RWarp, NWarp>,
            tuple<sequence<MIterPerWarp, MWarp>, sequence<KWarp, KIterPerWarp>>,
            tuple<sequence<0, 1, 0, 2>>,
            tuple<sequence<0, 1, 1, 0>>,
            std::conditional_t<kKMN, sequence<2, 1>, sequence<1, 2>>,
            std::conditional_t<kKMN, sequence<1, 0>, sequence<0, 1>>>{};
        return detail::make_embed_tile_distribution_encoding(
            outer, typename WarpGemm::AWarpDstrEncoding{});
    }
    CK_TILE_DEVICE static constexpr auto MakeGeneralBEncode()
    {
        constexpr index_t n_iter = kNWarpMajor ? 1 : 0;
        using NDims              = std::conditional_t<kNWarpMajor,
                                                      sequence<NWarp, NIterPerWarp>,
                                                      sequence<NIterPerWarp, NWarp>>;
        constexpr auto outer     = tile_distribution_encoding<
                sequence<RWarp, MWarp>,
                tuple<NDims, sequence<KWarp, KIterPerWarp>>,
                tuple<sequence<0, 0, 1, 2>>,
                tuple<sequence<0, 1, 1 - n_iter, 0>>,
                std::conditional_t<kKMN, sequence<2, 1>, sequence<1, 2>>,
                std::conditional_t<kKMN, sequence<1, n_iter>, sequence<n_iter, 1>>>{};
        return detail::make_embed_tile_distribution_encoding(
            outer, typename WarpGemm::BWarpDstrEncoding{});
    }
    CK_TILE_DEVICE static constexpr auto MakeGeneralCEncode()
    {
        constexpr index_t n_iter = kNWarpMajor ? 1 : 0;
        using NDims              = std::conditional_t<kNWarpMajor,
                                                      sequence<NWarp, NIterPerWarp>,
                                                      sequence<NIterPerWarp, NWarp>>;
        constexpr auto outer =
            tile_distribution_encoding<sequence<RWarp, KWarp>,
                                       tuple<sequence<MIterPerWarp, MWarp>, NDims>,
                                       tuple<sequence<0, 1, 2, 0>>,
                                       tuple<sequence<0, 1, 1 - n_iter, 1>>,
                                       sequence<1, 2>,
                                       sequence<0, n_iter>>{};
        return detail::make_embed_tile_distribution_encoding(
            outer, typename WarpGemm::CWarpDstrEncoding{});
    }
    static constexpr bool UseDefaultScheduler = (Problem::NumWaveGroups != 1);
    static_assert(!UseDefaultScheduler || !kGeneralWarps,
                  "the default scheduler's layouts take no warps on K, replicas or N-major warps");

    CK_TILE_DEVICE static constexpr auto MakeABlockDistributionEncode()
    {
        if constexpr(UseDefaultScheduler)
        {
            constexpr auto a_block_outer_dstr_encoding =
                tile_distribution_encoding<sequence<NWarp>,
                                           tuple<sequence<MIterPerWarp>, sequence<KIterPerWarp>>,
                                           tuple<>,
                                           tuple<>,
                                           sequence<1, 2>,
                                           sequence<0, 0>>{};

            constexpr auto a_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                a_block_outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{});

            return a_block_dstr_encode;
        }
        else if constexpr(kGeneralWarps)
            return MakeGeneralAEncode();
        else
        {
            if constexpr(BlockGemmLoopOrder == GemmLoopOrder::KMN)
            {
                constexpr auto a_block_outer_dstr_encoding = tile_distribution_encoding<
                    sequence<NWarp>,
                    tuple<sequence<MIterPerWarp, MWarp>, sequence<KIterPerWarp>>,
                    tuple<sequence<1, 0>>,
                    tuple<sequence<1, 0>>,
                    sequence<2, 1>,
                    sequence<0, 0>>{};

                constexpr auto a_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                    a_block_outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{});

                return a_block_dstr_encode;
            }
            else if constexpr(BlockGemmLoopOrder == GemmLoopOrder::MNK)
            {
                constexpr auto a_block_outer_dstr_encoding = tile_distribution_encoding<
                    sequence<NWarp>,
                    tuple<sequence<MIterPerWarp, MWarp>, sequence<KIterPerWarp>>,
                    tuple<sequence<1, 0>>,
                    tuple<sequence<1, 0>>,
                    sequence<1, 2>,
                    sequence<0, 0>>{};

                constexpr auto a_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                    a_block_outer_dstr_encoding, typename WarpGemm::AWarpDstrEncoding{});

                return a_block_dstr_encode;
            }
        }
    }

    CK_TILE_DEVICE static constexpr auto MakeBBlockDistributionEncode()
    {
        if constexpr(UseDefaultScheduler)
        {
            constexpr auto b_block_outer_dstr_encoding =
                tile_distribution_encoding<sequence<MWarp>,
                                           tuple<sequence<NIterPerWarp>, sequence<KIterPerWarp>>,
                                           tuple<>,
                                           tuple<>,
                                           sequence<1, 2>,
                                           sequence<0, 0>>{};
            constexpr auto b_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                b_block_outer_dstr_encoding, typename WarpGemm::BWarpDstrEncoding{});

            return b_block_dstr_encode;
        }
        else if constexpr(kGeneralWarps)
            return MakeGeneralBEncode();
        else
        {
            if constexpr(BlockGemmLoopOrder == GemmLoopOrder::KMN)
            {
                constexpr auto b_block_outer_dstr_encoding = tile_distribution_encoding<
                    sequence<MWarp>,
                    tuple<sequence<NIterPerWarp, NWarp>, sequence<KIterPerWarp>>,
                    tuple<sequence<0, 1>>,
                    tuple<sequence<0, 1>>,
                    sequence<2, 1>,
                    sequence<0, 0>>{};
                constexpr auto b_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                    b_block_outer_dstr_encoding, typename WarpGemm::BWarpDstrEncoding{});

                return b_block_dstr_encode;
            }
            else if constexpr(BlockGemmLoopOrder == GemmLoopOrder::MNK)
            {
                constexpr auto b_block_outer_dstr_encoding = tile_distribution_encoding<
                    sequence<MWarp>,
                    tuple<sequence<NIterPerWarp, NWarp>, sequence<KIterPerWarp>>,
                    tuple<sequence<0, 1>>,
                    tuple<sequence<0, 1>>,
                    sequence<1, 2>,
                    sequence<0, 0>>{};
                constexpr auto b_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                    b_block_outer_dstr_encoding, typename WarpGemm::BWarpDstrEncoding{});
                return b_block_dstr_encode;
            }
        }
    }

    CK_TILE_DEVICE static constexpr auto MakeCBlockDistributionEncode()
    {
        if constexpr(UseDefaultScheduler)
        {
            constexpr auto c_block_outer_dstr_encoding = tile_distribution_encoding<
                sequence<MWarp>,
                tuple<sequence<MIterPerWarp>, sequence<NIterPerWarp, NWarp>>,
                tuple<>,
                tuple<>,
                sequence<1, 2>,
                sequence<0, 0>>{};
            constexpr auto c_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                c_block_outer_dstr_encoding, typename WarpGemm::CWarpDstrEncoding{});

            return c_block_dstr_encode;
        }
        else if constexpr(kGeneralWarps)
            return MakeGeneralCEncode();
        else
        {
            constexpr auto c_block_outer_dstr_encoding = tile_distribution_encoding<
                sequence<>,
                tuple<sequence<MIterPerWarp, MWarp>, sequence<NIterPerWarp, NWarp>>,
                tuple<sequence<1, 2>>,
                tuple<sequence<1, 1>>,
                sequence<1, 2>,
                sequence<0, 0>>{};
            constexpr auto c_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                c_block_outer_dstr_encoding, typename WarpGemm::CWarpDstrEncoding{});

            return c_block_dstr_encode;
        }
    }

    struct no_scale
    {
    };

    // C += A * B
    template <typename CBlockTensor,
              typename ABlockTensor,
              typename BBlockTensor,
              typename AScaleFn = no_scale,
              typename BScaleFn = no_scale>
    CK_TILE_DEVICE void operator()(CBlockTensor& c_block_tensor,
                                   const ABlockTensor& a_block_tensor,
                                   const BBlockTensor& b_block_tensor,
                                   const AScaleFn& a_scale = {},
                                   const BScaleFn& b_scale = {}) const
    {
        constexpr bool kScaled = !std::is_same_v<remove_cvref_t<AScaleFn>, no_scale>;

        static_assert(std::is_same_v<ADataType, remove_cv_t<typename ABlockTensor::DataType>> &&
                          std::is_same_v<BDataType, remove_cv_t<typename BBlockTensor::DataType>> &&
                          std::is_same_v<CDataType, remove_cv_t<typename CBlockTensor::DataType>>,
                      "wrong!");

        // check ABC-block-distribution
        static_assert(
            std::is_same_v<remove_cvref_t<decltype(MakeABlockDistributionEncode())>,
                           remove_cvref_t<decltype(ABlockTensor::get_tile_distribution()
                                                       .get_static_tile_distribution_encoding())>>,
            "A distribution is wrong!");
        static_assert(
            std::is_same_v<remove_cvref_t<decltype(MakeBBlockDistributionEncode())>,
                           remove_cvref_t<decltype(BBlockTensor::get_tile_distribution()
                                                       .get_static_tile_distribution_encoding())>>,
            "B distribution is wrong!");
        static_assert(
            std::is_same_v<remove_cvref_t<decltype(MakeCBlockDistributionEncode())>,
                           remove_cvref_t<decltype(CBlockTensor::get_tile_distribution()
                                                       .get_static_tile_distribution_encoding())>>,
            "C distribution is wrong!");

        using AWarpDstr = typename WarpGemm::AWarpDstr;
        using BWarpDstr = typename WarpGemm::BWarpDstr;
        using CWarpDstr = typename WarpGemm::CWarpDstr;

        using AWarpTensor = typename WarpGemm::AWarpTensor;
        using BWarpTensor = typename WarpGemm::BWarpTensor;
        using CWarpTensor = typename WarpGemm::CWarpTensor;

        constexpr auto a_warp_y_lengths =
            to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_warp_y_lengths =
            to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto c_warp_y_lengths =
            to_sequence(CWarpDstr{}.get_ys_to_d_descriptor().get_lengths());

        constexpr auto a_warp_y_index_zeros = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto b_warp_y_index_zeros = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};
        constexpr auto c_warp_y_index_zeros = uniform_sequence_gen_t<CWarpDstr::NDimY, 0>{};

        // hot loop:
        if constexpr(BlockGemmLoopOrder == GemmLoopOrder::KMN)
        {
            // Policy::kKeepBFragments: the B fragments of the last WMMAs, kept alive by an
            // empty use of their registers ahead of the next WMMA (one 32-bit operand a dword)
            constexpr index_t kKeepB = detail::block_gemm_keep_b_fragments_v<Policy>;
            [[maybe_unused]] BWarpTensor keep_b[kKeepB > 0 ? kKeepB : 1];
            [[maybe_unused]] const auto keep_alive = [](const BWarpTensor& t) {
#if defined(__HIP_DEVICE_COMPILE__)
                const auto& buffer        = t.get_thread_buffer();
                constexpr index_t kDwords = sizeof(buffer) / 4;
                using Dwords              = ext_vector_t<float, kDwords>;
                const Dwords dwords       = bit_cast<Dwords>(buffer);
#pragma unroll
                for(index_t i = 0; i < kDwords; ++i)
                {
                    const float dword = dwords[i];
                    asm volatile("" : : "v"(dword));
                }
#else
                ignore = t;
#endif
            };
            static_ford<sequence<KIterPerWarp, MIterPerWarp>>{}([&](auto km) {
                constexpr auto kIter = number<km[number<0>{}]>{};
                constexpr auto mIter = number<km[number<1>{}]>{};
                // read A warp tensor from A Block window
                AWarpTensor a_warp_tensor;
                a_warp_tensor.get_thread_buffer() = a_block_tensor.get_y_sliced_thread_data(
                    merge_sequences(sequence<kIter, mIter>{}, a_warp_y_index_zeros),
                    merge_sequences(sequence<1, 1>{}, a_warp_y_lengths));

                static_for<0, NIterPerWarp, 1>{}([&](auto nIter) {
                    // read B warp tensor from B block tensor
                    BWarpTensor b_warp_tensor;
                    b_warp_tensor.get_thread_buffer() = b_block_tensor.get_y_sliced_thread_data(
                        merge_sequences(sequence<kIter, nIter>{}, b_warp_y_index_zeros),
                        merge_sequences(sequence<1, 1>{}, b_warp_y_lengths));

                    CWarpTensor c_warp_tensor;
                    c_warp_tensor.get_thread_buffer() = c_block_tensor.get_y_sliced_thread_data(
                        merge_sequences(sequence<mIter, nIter>{}, c_warp_y_index_zeros),
                        merge_sequences(sequence<1, 1>{}, c_warp_y_lengths));

                    if constexpr(kKeepB > 0)
                    {
                        constexpr index_t w = (kIter * MIterPerWarp + mIter) * NIterPerWarp + nIter;
                        static_for<0, (w < kKeepB ? w : kKeepB), 1>{}(
                            [&](auto i) { keep_alive(keep_b[i]); });
                    }

                    // warp GEMM
                    if constexpr(kScaled)
                    {
                        WarpGemm{}(c_warp_tensor,
                                   a_warp_tensor,
                                   b_warp_tensor,
                                   a_scale(mIter, kIter),
                                   b_scale(nIter, kIter));
                    }
                    else
                    {
                        WarpGemm{}(c_warp_tensor, a_warp_tensor, b_warp_tensor);
                    }

                    if constexpr(kKeepB > 0)
                    {
                        constexpr index_t w = (kIter * MIterPerWarp + mIter) * NIterPerWarp + nIter;
                        constexpr index_t kOlder = w < kKeepB - 1 ? w : kKeepB - 1;
                        static_for<0, kOlder, 1>{}([&](auto i) {
                            constexpr index_t j = kOlder - i;
                            keep_b[j]           = keep_b[j - 1];
                        });
                        keep_b[0] = b_warp_tensor;
                    }

                    // write C warp tensor into C block tensor
                    c_block_tensor.set_y_sliced_thread_data(
                        merge_sequences(sequence<mIter, nIter>{}, c_warp_y_index_zeros),
                        merge_sequences(sequence<1, 1>{}, c_warp_y_lengths),
                        c_warp_tensor.get_thread_buffer());
                });
            });
        }
        else if constexpr(BlockGemmLoopOrder == GemmLoopOrder::MNK)
        {
            static_ford<sequence<MIterPerWarp, NIterPerWarp, KIterPerWarp>>{}([&](auto mnk) {
                constexpr auto mIter = number<mnk[number<0>{}]>{};
                constexpr auto nIter = number<mnk[number<1>{}]>{};
                constexpr auto kIter = number<mnk[number<2>{}]>{};

                // read A warp tensor from A Block window
                AWarpTensor a_warp_tensor;

                a_warp_tensor.get_thread_buffer() = a_block_tensor.get_y_sliced_thread_data(
                    merge_sequences(sequence<mIter, kIter>{}, a_warp_y_index_zeros),
                    merge_sequences(sequence<1, 1>{}, a_warp_y_lengths));

                // read B warp tensor from B block tensor
                BWarpTensor b_warp_tensor;

                b_warp_tensor.get_thread_buffer() = b_block_tensor.get_y_sliced_thread_data(
                    merge_sequences(sequence<nIter, kIter>{}, b_warp_y_index_zeros),
                    merge_sequences(sequence<1, 1>{}, b_warp_y_lengths));

                // read C warp tensor from C block tensor
                CWarpTensor c_warp_tensor;

                c_warp_tensor.get_thread_buffer() = c_block_tensor.get_y_sliced_thread_data(
                    merge_sequences(sequence<mIter, nIter>{}, c_warp_y_index_zeros),
                    merge_sequences(sequence<1, 1>{}, c_warp_y_lengths));

                // warp GEMM
                if constexpr(kScaled)
                {
                    WarpGemm{}(c_warp_tensor,
                               a_warp_tensor,
                               b_warp_tensor,
                               a_scale(mIter, kIter),
                               b_scale(nIter, kIter));
                }
                else
                {
                    WarpGemm{}(c_warp_tensor, a_warp_tensor, b_warp_tensor);
                }

                // write C warp tensor into C block tensor
                c_block_tensor.set_y_sliced_thread_data(
                    merge_sequences(sequence<mIter, nIter>{}, c_warp_y_index_zeros),
                    merge_sequences(sequence<1, 1>{}, c_warp_y_lengths),
                    c_warp_tensor.get_thread_buffer());
            });
        }
    }

    template <bool NPairMajor = false,
              typename CBlockTensor,
              typename ABlockTensor,
              typename BBlockTensor,
              typename AfterWarp>
    CK_TILE_DEVICE void RunWithAfterWarp(CBlockTensor& c_block_tensor,
                                         const ABlockTensor& a_block_tensor,
                                         const BBlockTensor& b_block_tensor,
                                         AfterWarp&& after_warp) const
    {
        static_assert(BlockGemmLoopOrder == GemmLoopOrder::MNK);
        static_assert((MIterPerWarp == 1 || MIterPerWarp == 2) && NIterPerWarp == 4 &&
                      KIterPerWarp == 1);
        static_assert(std::is_same_v<ADataType, remove_cv_t<typename ABlockTensor::DataType>> &&
                          std::is_same_v<BDataType, remove_cv_t<typename BBlockTensor::DataType>> &&
                          std::is_same_v<CDataType, remove_cv_t<typename CBlockTensor::DataType>>,
                      "wrong!");

        static_assert(
            std::is_same_v<remove_cvref_t<decltype(MakeABlockDistributionEncode())>,
                           remove_cvref_t<decltype(ABlockTensor::get_tile_distribution()
                                                       .get_static_tile_distribution_encoding())>>,
            "A distribution is wrong!");
        static_assert(
            std::is_same_v<remove_cvref_t<decltype(MakeBBlockDistributionEncode())>,
                           remove_cvref_t<decltype(BBlockTensor::get_tile_distribution()
                                                       .get_static_tile_distribution_encoding())>>,
            "B distribution is wrong!");
        static_assert(
            std::is_same_v<remove_cvref_t<decltype(MakeCBlockDistributionEncode())>,
                           remove_cvref_t<decltype(CBlockTensor::get_tile_distribution()
                                                       .get_static_tile_distribution_encoding())>>,
            "C distribution is wrong!");

        using AWarpDstr = typename WarpGemm::AWarpDstr;
        using BWarpDstr = typename WarpGemm::BWarpDstr;
        using CWarpDstr = typename WarpGemm::CWarpDstr;

        using AWarpTensor = typename WarpGemm::AWarpTensor;
        using BWarpTensor = typename WarpGemm::BWarpTensor;
        using CWarpTensor = typename WarpGemm::CWarpTensor;

        constexpr auto a_warp_y_lengths =
            to_sequence(AWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto b_warp_y_lengths =
            to_sequence(BWarpDstr{}.get_ys_to_d_descriptor().get_lengths());
        constexpr auto c_warp_y_lengths =
            to_sequence(CWarpDstr{}.get_ys_to_d_descriptor().get_lengths());

        constexpr auto a_warp_y_index_zeros = uniform_sequence_gen_t<AWarpDstr::NDimY, 0>{};
        constexpr auto b_warp_y_index_zeros = uniform_sequence_gen_t<BWarpDstr::NDimY, 0>{};
        constexpr auto c_warp_y_index_zeros = uniform_sequence_gen_t<CWarpDstr::NDimY, 0>{};

        // Visit a pair of B fragments across M before advancing to the next pair.
        // This preserves A reuse inside the pair and releases B early for a reload.
        using Iterations =
            std::conditional_t<NPairMajor,
                               sequence<NIterPerWarp / 2, MIterPerWarp, 2, KIterPerWarp>,
                               sequence<1, MIterPerWarp, NIterPerWarp, KIterPerWarp>>;
        static_ford<Iterations>{}([&](auto mnk) {
            constexpr auto mIter = number<mnk[number<1>{}]>{};
            constexpr auto nIter =
                number<mnk[number<0>{}] * (NPairMajor ? 2 : NIterPerWarp) + mnk[number<2>{}]>{};
            constexpr auto kIter = number<mnk[number<3>{}]>{};

            AWarpTensor a_warp_tensor;
            a_warp_tensor.get_thread_buffer() = a_block_tensor.get_y_sliced_thread_data(
                merge_sequences(sequence<mIter, kIter>{}, a_warp_y_index_zeros),
                merge_sequences(sequence<1, 1>{}, a_warp_y_lengths));

            BWarpTensor b_warp_tensor;
            b_warp_tensor.get_thread_buffer() = b_block_tensor.get_y_sliced_thread_data(
                merge_sequences(sequence<nIter, kIter>{}, b_warp_y_index_zeros),
                merge_sequences(sequence<1, 1>{}, b_warp_y_lengths));

            CWarpTensor c_warp_tensor;
            c_warp_tensor.get_thread_buffer() = c_block_tensor.get_y_sliced_thread_data(
                merge_sequences(sequence<mIter, nIter>{}, c_warp_y_index_zeros),
                merge_sequences(sequence<1, 1>{}, c_warp_y_lengths));

            WarpGemm{}(c_warp_tensor, a_warp_tensor, b_warp_tensor);

            c_block_tensor.set_y_sliced_thread_data(
                merge_sequences(sequence<mIter, nIter>{}, c_warp_y_index_zeros),
                merge_sequences(sequence<1, 1>{}, c_warp_y_lengths),
                c_warp_tensor.get_thread_buffer());
            after_warp(mIter, nIter, kIter);
        });
    }

    CK_TILE_DEVICE static constexpr auto MakeCBlockTile()
    {
        if constexpr(UseDefaultScheduler)
        {
            constexpr auto c_block_outer_dstr_encoding = tile_distribution_encoding<
                sequence<MWarp>,
                tuple<sequence<MIterPerWarp>, sequence<NIterPerWarp, NWarp>>,
                tuple<>,
                tuple<>,
                sequence<1, 2>,
                sequence<0, 0>>{};

            constexpr auto c_block_dstr_encode = detail::make_embed_tile_distribution_encoding(
                c_block_outer_dstr_encoding, typename WarpGemm::CWarpDstrEncoding{});
            constexpr auto c_block_dstr = make_static_tile_distribution(c_block_dstr_encode);
            auto c_block_tensor         = make_static_distributed_tensor<CDataType>(c_block_dstr);
            return c_block_tensor;
        }
        else
        {
            constexpr auto c_block_dstr =
                make_static_tile_distribution(MakeCBlockDistributionEncode());
            auto c_block_tensor = make_static_distributed_tensor<CDataType>(c_block_dstr);
            return c_block_tensor;
        }
    }

    // C = A * B
    template <typename ABlockTensor, typename BBlockTensor>
    CK_TILE_DEVICE auto operator()(const ABlockTensor& a_block_tensor,
                                   const BBlockTensor& b_block_tensor) const
    {
        auto c_block_tensor = MakeCBlockTile();
        operator()(c_block_tensor, a_block_tensor, b_block_tensor);
        return c_block_tensor;
    }
};

} // namespace ck_tile
