// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

// NumMIter is the number of 16-row WMMA row tiles a wave owns: 2 for the M128 tiles, 1 for M64.
template <index_t NumSu, index_t NumMIter = 2>
struct FmhaTdmSchedScoreFragmentMappingFor
{
    static_assert(NumSu == 2 || NumSu == 3 || NumSu == 4 || NumSu == 8);
    static_assert(NumMIter == 1 || NumMIter == 2);
    using Pair = ext_vector_t<float, 2>;

    struct Coordinate
    {
        index_t msb;
        index_t su;
        index_t pair;
        index_t element;
    };

    static constexpr index_t kNumMIter         = NumMIter;
    static constexpr index_t kNumNIter         = NumSu * 2;
    static constexpr index_t kNumMsb           = 2 * NumMIter;
    static constexpr index_t kNumSu            = NumSu;
    static constexpr index_t kPairsPerFragment = 4;
    static constexpr index_t kElementsPerPair  = 2;
    static constexpr index_t kElementsPerWmma  = kPairsPerFragment * kElementsPerPair;
    static constexpr index_t kPairsPerMsb      = kNumSu * kPairsPerFragment;
    static constexpr index_t kElementsPerMsb   = kPairsPerMsb * kElementsPerPair;
    static constexpr index_t kThreadBufferSize = kNumMsb * kElementsPerMsb;
    static constexpr index_t kNIterPerSu       = 2;

    static_assert(kNumMIter * kNumNIter * kElementsPerWmma == kThreadBufferSize);
    static_assert(kNumSu * kNIterPerSu == kNumNIter);

    CK_TILE_HOST_DEVICE static constexpr index_t GetMIter(index_t msb) { return msb / 2; }

    CK_TILE_HOST_DEVICE static constexpr index_t GetNIterInSu(index_t msb) { return msb % 2; }

    CK_TILE_HOST_DEVICE static constexpr index_t GetFullNIter(index_t msb, index_t su)
    {
        return su * kNIterPerSu + GetNIterInSu(msb);
    }

    CK_TILE_HOST_DEVICE static constexpr index_t
    GetThreadBufferOffset(index_t msb, index_t pair, index_t element)
    {
        const index_t su               = pair / kPairsPerFragment;
        const index_t pair_in_fragment = pair % kPairsPerFragment;
        const index_t fragment         = GetMIter(msb) * kNumNIter + GetFullNIter(msb, su);
        return fragment * kElementsPerWmma + pair_in_fragment * kElementsPerPair + element;
    }

    CK_TILE_HOST_DEVICE static constexpr index_t GetPairBufferOffset(index_t msb, index_t pair)
    {
        return GetThreadBufferOffset(msb, pair, 0) / kElementsPerPair;
    }

    template <index_t Msb, index_t PairIndex, typename ScoreTensor>
    CK_TILE_HOST_DEVICE static constexpr Pair LoadPair(const ScoreTensor& score)
    {
        static_assert(Msb >= 0 && Msb < kNumMsb);
        static_assert(PairIndex >= 0 && PairIndex < kPairsPerMsb);
        static_assert(std::is_same_v<remove_cvref_t<typename ScoreTensor::DataType>, float>);
        static_assert(ScoreTensor::get_thread_buffer_size() == kThreadBufferSize);

        constexpr index_t pair_offset = GetPairBufferOffset(Msb, PairIndex);
        return score.get_thread_buffer().template get_as<Pair>(number<pair_offset>{});
    }

    template <index_t Msb, index_t PairIndex, typename ScoreTensor>
    CK_TILE_HOST_DEVICE static constexpr void StorePair(ScoreTensor& score, const Pair& value)
    {
        static_assert(Msb >= 0 && Msb < kNumMsb);
        static_assert(PairIndex >= 0 && PairIndex < kPairsPerMsb);
        static_assert(std::is_same_v<remove_cvref_t<typename ScoreTensor::DataType>, float>);
        static_assert(ScoreTensor::get_thread_buffer_size() == kThreadBufferSize);

        constexpr index_t pair_offset = GetPairBufferOffset(Msb, PairIndex);
        score.get_thread_buffer().template set_as<Pair>(number<pair_offset>{}, value);
    }

    CK_TILE_HOST_DEVICE static constexpr Coordinate DecodeThreadBufferOffset(index_t offset)
    {
        const index_t fragment            = offset / kElementsPerWmma;
        const index_t element_in_fragment = offset % kElementsPerWmma;
        const index_t m_iter              = fragment / kNumNIter;
        const index_t full_n_iter         = fragment % kNumNIter;
        const index_t su                  = full_n_iter / kNIterPerSu;
        const index_t n_iter_in_su        = full_n_iter % kNIterPerSu;
        const index_t pair_in_fragment    = element_in_fragment / kElementsPerPair;

        return Coordinate{m_iter * 2 + n_iter_in_su,
                          su,
                          su * kPairsPerFragment + pair_in_fragment,
                          element_in_fragment % kElementsPerPair};
    }

    CK_TILE_HOST_DEVICE static constexpr bool IsValidCoordinate(const Coordinate& coordinate)
    {
        return coordinate.msb >= 0 && coordinate.msb < kNumMsb && coordinate.su >= 0 &&
               coordinate.su < kNumSu && coordinate.pair >= 0 && coordinate.pair < kPairsPerMsb &&
               coordinate.element >= 0 && coordinate.element < kElementsPerPair &&
               coordinate.su == coordinate.pair / kPairsPerFragment;
    }

    CK_TILE_HOST_DEVICE static constexpr bool ValidateBijection()
    {
        bool seen[kThreadBufferSize] = {};

        for(index_t msb = 0; msb < kNumMsb; ++msb)
        {
            for(index_t pair = 0; pair < kPairsPerMsb; ++pair)
            {
                for(index_t element = 0; element < kElementsPerPair; ++element)
                {
                    const index_t offset      = GetThreadBufferOffset(msb, pair, element);
                    const index_t pair_offset = GetPairBufferOffset(msb, pair);
                    if(offset < 0 || offset >= kThreadBufferSize || seen[offset])
                    {
                        return false;
                    }

                    if(offset / kElementsPerPair != pair_offset)
                    {
                        return false;
                    }

                    seen[offset]                = true;
                    const Coordinate coordinate = DecodeThreadBufferOffset(offset);
                    if(!IsValidCoordinate(coordinate) || coordinate.msb != msb ||
                       coordinate.pair != pair || coordinate.element != element)
                    {
                        return false;
                    }
                }
            }
        }

        for(bool visited : seen)
        {
            if(!visited)
            {
                return false;
            }
        }

        return true;
    }
};

using FmhaTdmSchedScoreFragmentMapping = FmhaTdmSchedScoreFragmentMappingFor<4>;
static_assert(FmhaTdmSchedScoreFragmentMappingFor<2>::ValidateBijection());
static_assert(FmhaTdmSchedScoreFragmentMappingFor<3>::ValidateBijection());
static_assert(FmhaTdmSchedScoreFragmentMapping::ValidateBijection());
static_assert(FmhaTdmSchedScoreFragmentMappingFor<2, 1>::ValidateBijection());
static_assert(FmhaTdmSchedScoreFragmentMappingFor<4, 1>::ValidateBijection());
static_assert(FmhaTdmSchedScoreFragmentMappingFor<8, 1>::ValidateBijection());

template <index_t NumSu, index_t NumMIter = 2>
struct FmhaTdmSchedSplitSoftmaxFor
{
    using Mapping = FmhaTdmSchedScoreFragmentMappingFor<NumSu, NumMIter>;
    using Pair    = typename Mapping::Pair;

    struct Part1State
    {
        float row_max;
        float delta;
    };

    CK_TILE_DEVICE static float Max3(float x, float y, float z) { return max(max(x, y), z); }

    CK_TILE_DEVICE static float PermuteLaneX16(float value)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        const auto bits = bit_cast<std::uint32_t>(value);
        return bit_cast<float>(
            __builtin_amdgcn_permlanex16(bits, bits, 0x76543210, 0xfedcba98, false, false));
#else
        return value;
#endif
    }

    template <bool ValidateMax = false>
    CK_TILE_DEVICE static Part1State
    RunPart1(float lhs_local_max, float rhs_local_max, float old_max_log2e, float log2e_scale)
    {
        const float row_max = max(lhs_local_max, rhs_local_max);
        const float exponent_max =
            ValidateMax && row_max <= -numeric<float>::infinity() ? 0.0f : row_max;
        return Part1State{row_max, __builtin_fmaf(-exponent_max, log2e_scale, old_max_log2e)};
    }

    CK_TILE_DEVICE static Pair Broadcast(float value) { return Pair{value, value}; }

    CK_TILE_DEVICE static float Exp2(float value)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx125__)
        return __builtin_amdgcn_exp2f(value);
#else
        return exp2(value);
#endif
    }

    CK_TILE_DEVICE static Pair AddPair(Pair x, Pair y) { return x + y; }

    CK_TILE_DEVICE static Pair MulPair(Pair lhs, Pair rhs) { return lhs * rhs; }

    CK_TILE_DEVICE static float HorizontalAdd(Pair value) { return value[0] + value[1]; }

    template <index_t Msb, typename ScoreTensor>
    CK_TILE_DEVICE static float
    RunPart2LocalSum(ScoreTensor& score, float exponent_max, float log2e_scale)
    {
        static_assert(Msb >= 0 && Msb < Mapping::kNumMsb);
        static_assert(Mapping::kPairsPerMsb % 4 == 0);
        array<Pair, Mapping::kPairsPerMsb> exp_pairs{};
        const Pair scale_pair     = Broadcast(log2e_scale);
        const Pair neg_max_scaled = -Broadcast(exponent_max * log2e_scale);

        // Batch four score pairs before issuing v_exp_f32 so VALU FMA writes do not
        // immediately overwrite a VGPR read by the transcendental pipe (avoiding v_nop).
        static_for<0, Mapping::kPairsPerMsb, 4>{}([&](auto base) {
            constexpr index_t b = decltype(base)::value;
            const Pair d0       = __builtin_elementwise_fma(
                Mapping::template LoadPair<Msb, b + 0>(score), scale_pair, neg_max_scaled);
            const Pair d1 = __builtin_elementwise_fma(
                Mapping::template LoadPair<Msb, b + 1>(score), scale_pair, neg_max_scaled);
            const Pair d2 = __builtin_elementwise_fma(
                Mapping::template LoadPair<Msb, b + 2>(score), scale_pair, neg_max_scaled);
            const Pair d3 = __builtin_elementwise_fma(
                Mapping::template LoadPair<Msb, b + 3>(score), scale_pair, neg_max_scaled);
            exp_pairs(number<b + 0>{}) = Pair{Exp2(d0[0]), Exp2(d0[1])};
            exp_pairs(number<b + 1>{}) = Pair{Exp2(d1[0]), Exp2(d1[1])};
            exp_pairs(number<b + 2>{}) = Pair{Exp2(d2[0]), Exp2(d2[1])};
            exp_pairs(number<b + 3>{}) = Pair{Exp2(d3[0]), Exp2(d3[1])};
            Mapping::template StorePair<Msb, b + 0>(score, exp_pairs[number<b + 0>{}]);
            Mapping::template StorePair<Msb, b + 1>(score, exp_pairs[number<b + 1>{}]);
            Mapping::template StorePair<Msb, b + 2>(score, exp_pairs[number<b + 2>{}]);
            Mapping::template StorePair<Msb, b + 3>(score, exp_pairs[number<b + 3>{}]);
        });

        array<Pair, Mapping::kPairsPerMsb / 2> sum_l0{};
        static_for<0, Mapping::kPairsPerMsb / 2, 1>{}(
            [&](auto i) { sum_l0(i) = AddPair(exp_pairs[2 * i], exp_pairs[2 * i + 1]); });

        array<Pair, Mapping::kPairsPerMsb / 4> sum_l1{};
        static_for<0, Mapping::kPairsPerMsb / 4, 1>{}(
            [&](auto i) { sum_l1(i) = AddPair(sum_l0[2 * i], sum_l0[2 * i + 1]); });

        if constexpr(Mapping::kNumSu == 8)
        {
            array<Pair, Mapping::kPairsPerMsb / 8> sum_l2{};
            static_for<0, Mapping::kPairsPerMsb / 8, 1>{}(
                [&](auto i) { sum_l2(i) = AddPair(sum_l1[2 * i], sum_l1[2 * i + 1]); });
            array<Pair, Mapping::kPairsPerMsb / 16> sum_l3{};
            static_for<0, Mapping::kPairsPerMsb / 16, 1>{}(
                [&](auto i) { sum_l3(i) = AddPair(sum_l2[2 * i], sum_l2[2 * i + 1]); });
            return HorizontalAdd(AddPair(sum_l3[number<0>{}], sum_l3[number<1>{}]));
        }
        else if constexpr(Mapping::kNumSu == 4)
        {
            array<Pair, Mapping::kPairsPerMsb / 8> sum_l2{};
            static_for<0, Mapping::kPairsPerMsb / 8, 1>{}(
                [&](auto i) { sum_l2(i) = AddPair(sum_l1[2 * i], sum_l1[2 * i + 1]); });
            return HorizontalAdd(AddPair(sum_l2[number<0>{}], sum_l2[number<1>{}]));
        }
        else if constexpr(Mapping::kNumSu == 3)
        {
            return HorizontalAdd(
                AddPair(AddPair(sum_l1[number<0>{}], sum_l1[number<1>{}]), sum_l1[number<2>{}]));
        }
        else
        {
            return HorizontalAdd(AddPair(sum_l1[number<0>{}], sum_l1[number<1>{}]));
        }
    }

    CK_TILE_DEVICE static float MergeRowSum(float lhs, float rhs)
    {
        const float lane_sum = lhs + rhs;
        return lane_sum + PermuteLaneX16(lane_sum);
    }

    CK_TILE_DEVICE static float UpdateRowSum(float old_row_sum, float local_row_sum, float delta)
    {
        return __builtin_fmaf(Exp2(delta), old_row_sum, local_row_sum);
    }

    template <index_t Msb, typename OutputTensor>
    CK_TILE_DEVICE static void RescaleOutput(OutputTensor& output, float scale)
    {
        static_assert(Msb >= 0 && Msb < Mapping::kNumMsb);
        static_for<0, Mapping::kNumSu, 1>{}([&](auto output_tile) {
            RescaleOutputTile<Msb, decltype(output_tile)::value>(output, scale);
        });
    }

    template <index_t Msb, index_t OutputTile, typename OutputTensor>
    CK_TILE_DEVICE static void RescaleOutputTile(OutputTensor& output, float scale)
    {
        static_assert(Msb >= 0 && Msb < Mapping::kNumMsb);
        static_assert(OutputTile >= 0 && OutputTile < Mapping::kNumSu);
        constexpr index_t pair_begin = OutputTile * Mapping::kPairsPerFragment;
        const Pair scale_pair        = Broadcast(scale);
        static_for<0, Mapping::kPairsPerFragment, 1>{}([&](auto pair) {
            constexpr index_t pair_index = pair_begin + decltype(pair)::value;
            Mapping::template StorePair<Msb, pair_index>(
                output, MulPair(Mapping::template LoadPair<Msb, pair_index>(output), scale_pair));
        });
    }
};

using FmhaTdmSchedSplitSoftmax = FmhaTdmSchedSplitSoftmaxFor<4>;

} // namespace ck_tile
