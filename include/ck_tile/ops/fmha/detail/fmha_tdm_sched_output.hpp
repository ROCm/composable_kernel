// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/detail/fmha_o_tile_async_store.hpp"
#include "ck_tile/ops/fmha/detail/fmha_tdm_sched_softmax.hpp"

namespace ck_tile {

template <index_t ColumnGroups, index_t NumMIter = 2>
struct FmhaTdmSchedOutputFragmentsFor
{
    using Mapping  = FmhaTdmSchedScoreFragmentMappingFor<ColumnGroups, NumMIter>;
    using Fragment = fp32x8_t;

    static constexpr index_t kNumDmsb             = 2 * NumMIter;
    static constexpr index_t kNumN                = ColumnGroups;
    static constexpr index_t kNumFragments        = kNumDmsb * kNumN;
    static constexpr index_t kElementsPerFragment = 8;

    template <typename Initializer>
    CK_TILE_HOST_DEVICE static constexpr auto Make(Initializer&& initializer)
    {
        return generate_tuple([&](auto ordinal) { return initializer(ordinal); },
                              number<kNumFragments>{});
    }

    CK_TILE_HOST_DEVICE static constexpr auto MakeZero()
    {
        return Make([](auto) { return Fragment{}; });
    }

    template <index_t Ordinal, index_t Element>
    CK_TILE_HOST_DEVICE static constexpr index_t GetThreadBufferOffset()
    {
        static_assert(Ordinal >= 0 && Ordinal < kNumFragments);
        static_assert(Element >= 0 && Element < kElementsPerFragment);
        constexpr index_t d_msb = Ordinal / kNumN;
        constexpr index_t n     = Ordinal % kNumN;
        constexpr index_t pair  = n * Mapping::kPairsPerFragment + Element / 2;
        return Mapping::GetThreadBufferOffset(d_msb, pair, Element % 2);
    }

    CK_TILE_HOST_DEVICE static constexpr bool ValidateMapping()
    {
        bool seen[Mapping::kThreadBufferSize] = {};
        for(index_t ordinal = 0; ordinal < kNumFragments; ++ordinal)
        {
            const index_t d_msb = ordinal / kNumN;
            const index_t n     = ordinal % kNumN;
            for(index_t element = 0; element < kElementsPerFragment; ++element)
            {
                const index_t pair   = n * Mapping::kPairsPerFragment + element / 2;
                const index_t offset = Mapping::GetThreadBufferOffset(d_msb, pair, element % 2);
                if(offset < 0 || offset >= Mapping::kThreadBufferSize || seen[offset])
                {
                    return false;
                }
                seen[offset] = true;
            }
        }
        for(bool value : seen)
        {
            if(!value)
            {
                return false;
            }
        }
        return true;
    }

    template <typename OutputTensor, typename Fragments>
    CK_TILE_HOST_DEVICE static constexpr auto Reconstruct(const Fragments& fragments)
    {
        static_assert(OutputTensor::get_thread_buffer_size() == Mapping::kThreadBufferSize);
        auto output = OutputTensor{};
        static_ford<sequence<kNumFragments, kElementsPerFragment>>{}([&](auto indices) {
            constexpr index_t ordinal = indices[number<0>{}];
            constexpr index_t element = indices[number<1>{}];
            constexpr index_t offset  = GetThreadBufferOffset<ordinal, element>();
            output.get_thread_buffer()[number<offset>{}] = fragments.at(number<ordinal>{})[element];
        });
        return output;
    }
};

using FmhaTdmSchedOutputFragments = FmhaTdmSchedOutputFragmentsFor<4>;

static_assert(FmhaTdmSchedOutputFragments::kNumFragments == 16);
static_assert(FmhaTdmSchedOutputFragments::kNumFragments *
                  FmhaTdmSchedOutputFragments::kElementsPerFragment ==
              FmhaTdmSchedScoreFragmentMapping::kThreadBufferSize);
static_assert(FmhaTdmSchedOutputFragments::ValidateMapping());
static_assert(FmhaTdmSchedOutputFragmentsFor<2, 1>::kNumFragments == 4 &&
              FmhaTdmSchedOutputFragmentsFor<2, 1>::ValidateMapping());
static_assert(FmhaTdmSchedOutputFragmentsFor<4, 1>::kNumFragments == 8 &&
              FmhaTdmSchedOutputFragmentsFor<4, 1>::ValidateMapping());

// The O tile through the K0 and K1 slots (fmha_store_o_tile_async_from_lds), the stores
// waited for: the workgroup's LDS must not be released while the stores still read the LDS.
template <typename FmhaPipeline, typename ODataType, typename OAccTile>
CK_TILE_DEVICE void fmha_tdm_sched_store_o_tile_async_from_lds(void* o_lds,
                                                               ODataType* o_tile_ptr,
                                                               index_t stride_o,
                                                               index_t num_valid_rows,
                                                               const OAccTile& o_acc_tile)
{
    constexpr index_t kM           = FmhaPipeline::kM0;
    constexpr index_t kN           = FmhaPipeline::kN1;
    constexpr index_t kStoreBytes  = kFmhaOTileAsyncStoreBytes;
    constexpr index_t kLdsRowElems = kN + kStoreBytes / sizeof(ODataType);
    static_assert(FmhaPipeline::Policy::kLdsOffsetK1 ==
                      FmhaPipeline::Policy::kLdsOffsetK0 + FmhaPipeline::Policy::kKFootprintBytes,
                  "K1 must immediately follow K0 in LDS for contiguous O staging");
    static_assert(kM * kLdsRowElems * sizeof(ODataType) <=
                      2 * FmhaPipeline::Policy::kKFootprintBytes,
                  "O staging must fit in the dead K0+K1 LDS slots");
    static_assert(kLdsRowElems * sizeof(ODataType) % kStoreBytes == 0);
    static_assert(FmhaPipeline::Policy::GetLdsOffsetK0() % kStoreBytes == 0);

    // K0 and K1 are reused: wait for every wave's TDM writes and LDS reads of them.
    s_wait_tensorcnt<0>();
    block_sync_lds<0>();
    fmha_store_o_tile_async_from_lds<kM, kN, kLdsRowElems, FmhaPipeline::kBlockSize>(
        o_lds, o_tile_ptr, stride_o, num_valid_rows, o_acc_tile);
    amd_async_global_store_from_lds_wait();
}

} // namespace ck_tile
