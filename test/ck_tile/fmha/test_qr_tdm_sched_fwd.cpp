// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "ck_tile/host/device_memory.hpp"
#include "fmha_reference.hpp"
#include "fmha_test_common.hpp"

#ifndef DataTypeConfig
#define DataTypeConfig FmhaFwdFp16
#endif

namespace {

using Data = typename FmhaFwdTypeConfig<DataTypeConfig>::QDataType;
static_assert(std::is_same_v<DataTypeConfig, FmhaFwdFp16> ||
              std::is_same_v<DataTypeConfig, FmhaFwdBf16>);
constexpr const char* kDataType = std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? "fp16" : "bf16";
namespace reference             = ck_tile::test::reference;

enum class SequencePointers
{
    Batch,
    Packed,
    PerSequence,
    Cumulative,
    AboveCuGrid,
    BatchCumulative,
    BatchCumulativeQ,
    BatchCumulativeK,
    BatchAboveCuGrid,
};

constexpr bool IsBatchCumulative(SequencePointers pointers)
{
    return pointers == SequencePointers::BatchCumulative ||
           pointers == SequencePointers::BatchCumulativeQ ||
           pointers == SequencePointers::BatchCumulativeK;
}

struct ForwardCase
{
    const char* name;
    int dimension;
    int query_length;
    int key_length;
    mask_enum mask;
    bool bhsd;
    int query_heads;
    int kv_heads;
    SequencePointers pointers;
    int expected_n;
    bool scheduled          = true;
    int window_size_left    = -1;
    int window_size_right   = 0;
    int second_query_length = 63;
    int second_key_length   = 513;
    bool square_causal      = false;
    bool virtual_sink       = false;
    int layout_padding      = 0; // bit0: row pitch; bit1: head gap; bit2: batch gap
};

// Sixteen bounded inputs, each checked with and without LSE in both dtype binaries.
// Q127 must select qr_tdm_pingpong; every other input selects sched on the grids it keeps
// (ExpectedKernel; D192 needs at least one M128 block a CU, which only the grid cases reach).
constexpr std::array<ForwardCase, 16> kCases{{
    {"D64DenseK511", 64, 128, 511, mask_enum::no_mask, false, 2, 1, SequencePointers::Batch, 64},
    {"D64TopLeftK512",
     64,
     128,
     512,
     mask_enum::mask_top_left,
     true,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D64BottomRightK513",
     64,
     128,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     64},
    {"D64Q127Fallback",
     64,
     127,
     512,
     mask_enum::no_mask,
     true,
     1,
     1,
     SequencePointers::Batch,
     64,
     false},
    {"D128DenseK511", 128, 128, 511, mask_enum::no_mask, false, 2, 1, SequencePointers::Batch, 128},
    {"D128TopLeftK512",
     128,
     128,
     512,
     mask_enum::mask_top_left,
     true,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BottomRightK513",
     128,
     128,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128Q127Fallback",
     128,
     127,
     512,
     mask_enum::no_mask,
     true,
     1,
     1,
     SequencePointers::Batch,
     64,
     false},
    {"D192DenseK511N64",
     192,
     128,
     511,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Batch,
     64},
    {"D192DenseK512N128",
     192,
     128,
     512,
     mask_enum::no_mask,
     true,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D192BottomRightK513N64",
     192,
     128,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     64},
    {"D192Q127Fallback",
     192,
     127,
     512,
     mask_enum::no_mask,
     true,
     1,
     1,
     SequencePointers::Batch,
     64,
     false},
    {"D192GroupGridAboveCuN64",
     192,
     128,
     512,
     mask_enum::no_mask,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     64},
    {"D192GroupPackedN128",
     192,
     128,
     512,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Packed,
     128},
    {"D192GroupPerSequenceTopLeftN64",
     192,
     128,
     511,
     mask_enum::mask_top_left,
     false,
     2,
     1,
     SequencePointers::PerSequence,
     64},
    {"D192GroupCumulativeBottomRightN64",
     192,
     128,
     511,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Cumulative,
     64},
}};

// These inputs extend coverage without changing the original sixteen inputs or their indices.
constexpr std::array<ForwardCase, 31> kAdditionalCases{{
    {"D64GroupDense", 64, 128, 512, mask_enum::no_mask, false, 2, 1, SequencePointers::Packed, 64},
    {"D128GroupDense",
     128,
     128,
     512,
     mask_enum::no_mask,
     true,
     2,
     1,
     SequencePointers::Packed,
     128},
    {"D64BatchLocalN64",
     64,
     256,
     513,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     64,
     true,
     31,
     7},
    {"D64GroupLocalN64",
     64,
     256,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::PerSequence,
     64,
     true,
     31,
     7},
    {"D128BatchLocalN128",
     128,
     256,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     128,
     true,
     31,
     7},
    {"D128GroupLocalN128",
     128,
     256,
     513,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Cumulative,
     128,
     true,
     31,
     7},
    {"D192BatchLocalN64",
     192,
     256,
     513,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     64,
     true,
     31,
     7},
    {"D192GroupLocalN64",
     192,
     256,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::PerSequence,
     64,
     true,
     31,
     7},
    {"D64BatchMultiMSquareCausalBhsd",
     64,
     512,
     512,
     mask_enum::mask_top_left,
     true,
     2,
     1,
     SequencePointers::Batch,
     128,
     true,
     -1,
     0,
     512,
     512,
     true},
    {"D64GroupMultiMSquareCausalBhsd",
     64,
     512,
     512,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Packed,
     64,
     true,
     -1,
     0,
     512,
     512,
     true},
    {"D128BatchMultiMSquareCausalBhsd",
     128,
     512,
     512,
     mask_enum::mask_top_left,
     true,
     2,
     1,
     SequencePointers::Batch,
     128,
     true,
     -1,
     0,
     512,
     512,
     true},
    {"D128GroupMultiMSquareCausalBhsd",
     128,
     512,
     512,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     512,
     512,
     true},
    {"D192BatchMultiMSquareCausalN128Bhsd",
     192,
     512,
     512,
     mask_enum::mask_top_left,
     true,
     2,
     1,
     SequencePointers::Batch,
     128,
     true,
     -1,
     0,
     512,
     512,
     true},
    {"D192GroupMultiMSquareCausalN128Bhsd",
     192,
     512,
     512,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     512,
     512,
     true},
    {"D128BatchTail1",
     128,
     129,
     512,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BatchTail17",
     128,
     145,
     513,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BatchTail49",
     128,
     177,
     512,
     mask_enum::mask_top_left,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BatchTail70",
     128,
     198,
     512,
     mask_enum::no_mask,
     true,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BatchTail80",
     128,
     208,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BatchTail127",
     128,
     255,
     512,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128GroupTail1",
     128,
     128,
     512,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     1,
     513},
    {"D128GroupTail17",
     128,
     128,
     512,
     mask_enum::no_mask,
     true,
     2,
     1,
     SequencePointers::PerSequence,
     128,
     true,
     -1,
     0,
     17,
     513},
    {"D128GroupTail70",
     128,
     128,
     512,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Cumulative,
     128,
     true,
     -1,
     0,
     70,
     513},
    // Windows wider than the 256 keys qr_tdm_pingpong keeps at D128 (IsPingPongPrefill; D64
    // and D192 split by the grid alone), with a right side: the scheduled finite-window path
    // (769 keys: the first K tile at Q origin zero is past the K origin). D64 in either mode
    // and D128 in group mode: D128 batch mode and D192 run pingpong on grids this small.
    {"D64BatchWideLocalN64",
     64,
     256,
     769,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     64,
     true,
     300,
     7},
    {"D64GroupWideLocalN64",
     64,
     256,
     769,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::PerSequence,
     64,
     true,
     300,
     7},
    {"D128GroupWideLocalN128",
     128,
     256,
     769,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Cumulative,
     128,
     true,
     300,
     7},
    // D128 batch mode and D192 on a grid just above one M128 block a CU (the fewest batches
    // of one head that exceed the CU count: under the two (batch, head) pairs per CU that
    // D128 batch mode leaves pingpong below 640 rows, and under the 1.25 blocks a CU from
    // which D192 is pingpong's): the scheduled dense, tail and finite-window paths that a
    // grid under the CU count gives qr_tdm_pingpong (IsPingPongPrefill).
    {"D128BatchGridAboveCuDenseN128",
     128,
     128,
     512,
     mask_enum::no_mask,
     true,
     1,
     1,
     SequencePointers::BatchAboveCuGrid,
     128},
    {"D128BatchGridAboveCuTailBottomRightN128",
     128,
     191,
     513,
     mask_enum::mask_bottom_right,
     false,
     1,
     1,
     SequencePointers::BatchAboveCuGrid,
     128},
    {"D128BatchGridAboveCuWideLocalN128",
     128,
     256,
     769,
     mask_enum::mask_bottom_right,
     true,
     1,
     1,
     SequencePointers::BatchAboveCuGrid,
     128,
     true,
     300,
     7},
    {"D192BatchGridAboveCuDenseN64",
     192,
     128,
     512,
     mask_enum::no_mask,
     false,
     1,
     1,
     SequencePointers::BatchAboveCuGrid,
     64},
    {"D192BatchGridAboveCuWideLocalN64",
     192,
     256,
     769,
     mask_enum::mask_bottom_right,
     true,
     1,
     1,
     SequencePointers::BatchAboveCuGrid,
     64,
     true,
     300,
     7},
}};

constexpr auto kVirtualSinkCases = [] {
    // Exercise masked and D192 group finite-sink fallback.
    std::array<ForwardCase, 8> cases{kCases[0],
                                     kCases[4],
                                     kCases[8],
                                     kCases[9],
                                     kCases[10],
                                     kCases[13],
                                     kAdditionalCases[0],
                                     kAdditionalCases[1]};
    constexpr std::array<const char*, 8> names{"D64VirtualSink",
                                               "D128VirtualSink",
                                               "D192N64VirtualSink",
                                               "D192N128VirtualSink",
                                               "D192BottomRightVirtualSink",
                                               "D192GroupVirtualSink",
                                               "D64GroupVirtualSink",
                                               "D128GroupVirtualSink"};
    for(std::size_t i = 0; i < cases.size(); ++i)
    {
        cases[i].name         = names[i];
        cases[i].virtual_sink = true;
    }
    return cases;
}();

// Keep heterogeneous average-K boundaries after all earlier inputs and indices.
constexpr std::array<ForwardCase, 2> kSelectorCases{{
    {"D192GroupPackedAverageBelowN64",
     192,
     128,
     511,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Packed,
     64,
     true,
     -1,
     0,
     63,
     512},
    {"D192GroupPackedAverageExactN128",
     192,
     128,
     511,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     63,
     513},
}};

// Masked batch inputs with a partial last query tile (seqlen_q % 128 != 0), whose padding rows
// must not force the per-pixel mask on valid rows, and 128-aligned masked inputs that dispatch the
// instances without sequence padding. Appended after every earlier input and index.
constexpr std::array<ForwardCase, 12> kPartialQueryCases{{
    {"D64BatchPartialQBottomRightNoPadK",
     64,
     1000,
     1024,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D64BatchPartialQTopLeftBhsd",
     64,
     200,
     700,
     mask_enum::mask_top_left,
     true,
     2,
     1,
     SequencePointers::Batch,
     64},
    {"D64BatchAlignedBottomRightNoPad",
     64,
     512,
     1024,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BatchPartialQTopLeftBhsd",
     128,
     200,
     512,
     mask_enum::mask_top_left,
     true,
     2,
     1,
     SequencePointers::Batch,
     128},
    {"D128BatchPartialQLocal",
     128,
     1000,
     1300,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     128,
     true,
     31,
     7},
    {"D192BatchPartialQSquareCausalN128Bhsd",
     192,
     1000,
     1000,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     128,
     true,
     -1,
     0,
     63,
     513,
     true},
    {"D192BatchPartialQBottomRightN64Bhsd",
     192,
     1000,
     1100,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     64},
    {"D192BatchPartialQLocalN64",
     192,
     300,
     700,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     64,
     true,
     31,
     7},
    {"D192BatchAlignedTopLeftN64NoPad",
     192,
     512,
     1024,
     mask_enum::mask_top_left,
     false,
     2,
     1,
     SequencePointers::Batch,
     64},
    // One valid row in the last query tile, and the window's lower edge crosses that row exactly at
    // a key-tile boundary (y = -64, key tile 192): the valid-row bound must include the last row.
    {"D64BatchLocalOneRowTail",
     64,
     129,
     257,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     64,
     true,
     63,
     7},
    {"D192BatchLocalOneRowTailN64",
     192,
     129,
     257,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     64,
     true,
     63,
     7},
    {"D128GroupPartialQBottomRight",
     128,
     1000,
     1000,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     128},
}};

// Exercise every output row and component of the wider D64 key tile with the independent FP32
// reference. Both FP16 and BF16 select N128 inside this contract. Append
// these inputs so every earlier case index remains stable.
constexpr int kD64WideTileN = 128;
constexpr std::array<ForwardCase, 4> kD64WideTileCases{{
    {"D64BatchWideTileDense256",
     64,
     256,
     256,
     mask_enum::no_mask,
     false,
     4,
     2,
     SequencePointers::Batch,
     kD64WideTileN},
    {"D64BatchWideTileTopLeft256",
     64,
     256,
     256,
     mask_enum::mask_top_left,
     false,
     4,
     2,
     SequencePointers::Batch,
     kD64WideTileN},
    {"D64BatchWideTileBottomRight256",
     64,
     256,
     256,
     mask_enum::mask_bottom_right,
     false,
     4,
     2,
     SequencePointers::Batch,
     kD64WideTileN},
    {"D64BatchWideTileDense768",
     64,
     768,
     768,
     mask_enum::no_mask,
     false,
     4,
     1,
     SequencePointers::Batch,
     kD64WideTileN},
}};

// Preserve all earlier case indices. These cases separate physical batch strides from
// heterogeneous logical lengths and check every output component/gap with the FP32 oracle.
constexpr std::array<ForwardCase, 16> kD64ExpandedCases = [] {
    std::array<ForwardCase, 16> cases{{
        {"D64DenseRectangularBshd",
         64,
         384,
         512,
         mask_enum::no_mask,
         false,
         4,
         2,
         SequencePointers::Batch,
         128},
        {"D64DenseRectangularBhsd",
         64,
         512,
         384,
         mask_enum::no_mask,
         true,
         4,
         2,
         SequencePointers::Batch,
         128},
        {"D64DensePartialQueryBhsd",
         64,
         129,
         256,
         mask_enum::no_mask,
         true,
         4,
         2,
         SequencePointers::Batch,
         128},
        {"D64DenseStridePaddingBshd",
         64,
         512,
         512,
         mask_enum::no_mask,
         false,
         4,
         2,
         SequencePointers::Batch,
         128},
        {"D64CausalStridePaddingBhsd",
         64,
         512,
         512,
         mask_enum::mask_top_left,
         true,
         4,
         2,
         SequencePointers::Batch,
         128},
        {"D64GroupWidePerSequenceDense",
         64,
         1024,
         2048,
         mask_enum::no_mask,
         false,
         4,
         2,
         SequencePointers::PerSequence,
         128},
        {"D64GroupWideCumulativeCausal",
         64,
         1024,
         2048,
         mask_enum::mask_bottom_right,
         true,
         4,
         2,
         SequencePointers::Cumulative,
         128},
        {"D64BatchWideCumulativeDense",
         64,
         384,
         512,
         mask_enum::no_mask,
         false,
         4,
         2,
         SequencePointers::BatchCumulative,
         128},
        {"D64BatchWideCumulativeQOnlyCausal",
         64,
         384,
         512,
         mask_enum::mask_bottom_right,
         true,
         4,
         2,
         SequencePointers::BatchCumulativeQ,
         64},
        {"D64BatchWideCumulativeKOnlyDense",
         64,
         384,
         512,
         mask_enum::no_mask,
         false,
         4,
         2,
         SequencePointers::BatchCumulativeK,
         128},
        {"D64DenseKeyTailRetainsN64",
         64,
         256,
         257,
         mask_enum::no_mask,
         true,
         4,
         2,
         SequencePointers::Batch,
         64},
        {"D64FiniteLeft127WideBhsd",
         64,
         1024,
         1024,
         mask_enum::mask_top_left,
         true,
         4,
         2,
         SequencePointers::Batch,
         128},
        {"D64FiniteLeft31RetainsN64",
         64,
         1024,
         1024,
         mask_enum::mask_top_left,
         true,
         4,
         2,
         SequencePointers::Batch,
         64},
        {"D64RectangularRightWindowRetainsN64",
         64,
         300,
         700,
         mask_enum::mask_bottom_right,
         false,
         4,
         2,
         SequencePointers::Batch,
         64},
        {"D64CausalKeyTailRetainsN64",
         64,
         256,
         257,
         mask_enum::mask_top_left,
         true,
         4,
         2,
         SequencePointers::Batch,
         64},
        {"D64BatchLargeCumulativeQOnlyCausal",
         64,
         1024,
         2048,
         mask_enum::mask_bottom_right,
         true,
         4,
         2,
         SequencePointers::BatchCumulativeQ,
         128},
    }};
    cases[3].layout_padding = cases[4].layout_padding = 7;
    for(int index : {5, 6})
    {
        cases[index].second_query_length = 200;
        cases[index].second_key_length   = 1577;
    }
    for(int index : {7, 8, 9, 15})
    {
        cases[index].second_query_length = 200;
        cases[index].second_key_length   = 311;
    }
    cases[11].window_size_left  = 127;
    cases[12].window_size_left  = 31;
    cases[13].window_size_left  = 127;
    cases[13].window_size_right = 7;
    return cases;
}();

// D64 and D128 N128 inputs whose M128 grid exceeds the CU count, so the M64 tile's grid predicate
// fails and the M128xN128 scheduled tile runs (every other D64 or D128 N128 scheduled input here
// takes M64). Appended so every earlier case index remains stable.
constexpr std::array<ForwardCase, 4> kSchedM128GridCases{{
    {"D64GroupGridAboveCuM128Dense",
     64,
     128,
     1024,
     mask_enum::no_mask,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
    {"D64GroupGridAboveCuM128BottomRight",
     64,
     128,
     1024,
     mask_enum::mask_bottom_right,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
    {"D128GroupGridAboveCuM128Dense",
     128,
     128,
     1024,
     mask_enum::no_mask,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
    {"D128GroupGridAboveCuM128BottomRight",
     128,
     128,
     1024,
     mask_enum::mask_bottom_right,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
}};

// As kSchedM128GridCases, with three query tiles in the first sequence (q 384, so the M128 grid
// is 3 * (CU / 3 + 1) blocks, above the CU count and under the two blocks a CU from which D64 is
// qr_tdm_pingpong's, and max_seqlen_q stays below the M64 fill-once threshold): the M128xN128
// scheduled tile walks several Q tiles of one group sequence, including the causal tile order.
// Batch mode needs no such case: it has no M64 tile, so its D64 / D128 N128 cases above already
// run M128 with up to eight Q tiles. Appended so every earlier case index remains stable.
constexpr std::array<ForwardCase, 4> kSchedM128MultiTileCases{{
    {"D64GroupGridAboveCuM128MultiTileDense",
     64,
     384,
     1024,
     mask_enum::no_mask,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
    {"D64GroupGridAboveCuM128MultiTileBottomRight",
     64,
     384,
     1024,
     mask_enum::mask_bottom_right,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
    {"D128GroupGridAboveCuM128MultiTileDense",
     128,
     384,
     1024,
     mask_enum::no_mask,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
    {"D128GroupGridAboveCuM128MultiTileBottomRight",
     128,
     384,
     1024,
     mask_enum::mask_bottom_right,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     128},
}};

constexpr int kCaseCount = static_cast<int>(
    kCases.size() + kAdditionalCases.size() + kVirtualSinkCases.size() + kSelectorCases.size() +
    kPartialQueryCases.size() + kD64WideTileCases.size() + kD64ExpandedCases.size() +
    kSchedM128GridCases.size() + kSchedM128MultiTileCases.size());

const ForwardCase& GetCase(int index)
{
    if(index < static_cast<int>(kCases.size()))
        return kCases[index];
    index -= static_cast<int>(kCases.size());
    if(index < static_cast<int>(kAdditionalCases.size()))
        return kAdditionalCases[index];
    index -= static_cast<int>(kAdditionalCases.size());
    if(index < static_cast<int>(kVirtualSinkCases.size()))
        return kVirtualSinkCases[index];
    index -= static_cast<int>(kVirtualSinkCases.size());
    if(index < static_cast<int>(kSelectorCases.size()))
        return kSelectorCases[index];
    index -= static_cast<int>(kSelectorCases.size());
    if(index < static_cast<int>(kPartialQueryCases.size()))
        return kPartialQueryCases[index];
    index -= static_cast<int>(kPartialQueryCases.size());
    if(index < static_cast<int>(kD64WideTileCases.size()))
        return kD64WideTileCases[index];
    index -= static_cast<int>(kD64WideTileCases.size());
    if(index < static_cast<int>(kD64ExpandedCases.size()))
        return kD64ExpandedCases[index];
    index -= static_cast<int>(kD64ExpandedCases.size());
    if(index < static_cast<int>(kSchedM128GridCases.size()))
        return kSchedM128GridCases[index];
    return kSchedM128MultiTileCases[index - kSchedM128GridCases.size()];
}

enum class ValuePattern
{
    Signed,
    Constant,
    Nonnegative,
};

std::vector<int32_t> Starts(const std::vector<int32_t>& lengths)
{
    std::vector<int32_t> starts(lengths.size() + 1, 0);
    std::partial_sum(lengths.begin(), lengths.end(), starts.begin() + 1);
    return starts;
}

struct Sequences
{
    std::vector<int32_t> q_lengths, k_lengths, q_starts, k_starts, q_cumulative, k_cumulative;
    bool group;
    int physical_q_rows, physical_k_rows;
};

Sequences MakeSequences(const ForwardCase& c, int num_cus)
{
    Sequences sequences;
    // Batch mode on a grid above the CU count: batches of the case's lengths.
    const bool batch_above_cu = c.pointers == SequencePointers::BatchAboveCuGrid;
    sequences.group =
        c.pointers != SequencePointers::Batch && !IsBatchCumulative(c.pointers) && !batch_above_cu;
    // A grid above the CU count: the fewest batches (of one head) whose M128 blocks exceed it,
    // CU + 1 for one query tile. It stays within a query's tiles of one block a CU: inside
    // D192's scheduled grids (under 1.25 blocks a CU) and D64's (under two).
    const int q_tiles   = (c.query_length + 127) / 128;
    const bool above_cu = c.pointers == SequencePointers::AboveCuGrid || batch_above_cu;
    const int batch     = above_cu ? num_cus / q_tiles + 1 : sequences.group || c.scheduled ? 2 : 1;
    sequences.q_lengths.assign(batch, c.query_length);
    sequences.k_lengths.assign(batch, c.key_length);
    if(c.pointers == SequencePointers::AboveCuGrid)
    {
        // max_seqlen_q is the actual maximum (the first sequence's query_length). All groups
        // are nonempty, so get_num_blocks(128) = batch * 1 * ceil(query_length/128) exceeds CU.
        std::fill(sequences.q_lengths.begin() + 1, sequences.q_lengths.end(), 1);
    }
    else if(sequences.group)
    {
        sequences.q_lengths[1] = c.second_query_length;
        sequences.k_lengths[1] = c.second_key_length;
    }
    else if(IsBatchCumulative(c.pointers))
    {
        if(c.pointers != SequencePointers::BatchCumulativeK)
            sequences.q_lengths[1] = c.second_query_length;
        if(c.pointers != SequencePointers::BatchCumulativeQ)
            sequences.k_lengths[1] = c.second_key_length;
    }
    auto physical_q =
        sequences.group ? sequences.q_lengths : std::vector<int32_t>(batch, c.query_length);
    auto physical_k =
        sequences.group ? sequences.k_lengths : std::vector<int32_t>(batch, c.key_length);
    if(c.pointers == SequencePointers::PerSequence || c.pointers == SequencePointers::Cumulative)
    {
        // Real gaps separate the physical starts from either logical-length API.
        for(auto& length : physical_q)
            length += 9;
        for(auto& length : physical_k)
            length += 17;
    }
    sequences.q_starts        = Starts(physical_q);
    sequences.k_starts        = Starts(physical_k);
    sequences.q_cumulative    = Starts(sequences.q_lengths);
    sequences.k_cumulative    = Starts(sequences.k_lengths);
    sequences.physical_q_rows = sequences.group ? sequences.q_starts.back() : c.query_length;
    sequences.physical_k_rows = sequences.group ? sequences.k_starts.back() : c.key_length;
    return sequences;
}

struct Layout
{
    std::size_t head_stride, row_stride, batch_stride, elements;

    Layout(int batch,
           int heads,
           int physical_rows,
           int dimension,
           bool bhsd,
           bool group,
           int padding = 0)
    {
        const bool row_pad = padding & 1, head_pad = padding & 2, batch_pad = padding & 4;
        if(bhsd)
        {
            row_stride  = dimension + (row_pad ? 8 : 0);
            head_stride = static_cast<std::size_t>(physical_rows - 1) * row_stride + dimension +
                          (head_pad ? 16 : 0);
        }
        else
        {
            head_stride = dimension + (head_pad ? 8 : 0);
            row_stride =
                static_cast<std::size_t>(heads - 1) * head_stride + dimension + (row_pad ? 16 : 0);
        }
        batch_stride = static_cast<std::size_t>(heads - 1) * head_stride +
                       static_cast<std::size_t>(physical_rows - 1) * row_stride + dimension +
                       (batch_pad ? 32 : 0);
        elements = batch_stride * (group ? 1 : batch);
    }

    std::size_t SequenceOffset(int batch, int32_t physical_start, bool group) const
    {
        return group ? static_cast<std::size_t>(physical_start) * row_stride
                     : static_cast<std::size_t>(batch) * batch_stride;
    }

    reference::FloatView View(const std::vector<float>& data, std::size_t offset) const
    {
        return {data.data(), data.size(), offset, head_stride, row_stride, 1};
    }
};

std::vector<Data> MakeInput(const Layout& layout,
                            const std::vector<int32_t>& lengths,
                            const std::vector<int32_t>& starts,
                            int heads,
                            int dimension,
                            bool group,
                            int phase,
                            ValuePattern value_pattern = ValuePattern::Signed)
{
    // Distinct padding exposes accidental inclusion of a physical gap in softmax.
    std::vector<Data> data(layout.elements, ck_tile::type_convert<Data>(2.0f));
    for(std::size_t batch = 0; batch < lengths.size(); ++batch)
        for(int head = 0; head < heads; ++head)
            for(int row = 0; row < lengths[batch]; ++row)
                for(int dim = 0; dim < dimension; ++dim)
                {
                    float value =
                        0.35f * std::sin((row + 1) * (0.061f + phase * 0.017f) +
                                         (dim + 1) * 0.137f + head * 0.53f + batch * 0.29f) +
                        0.11f * std::cos((row + 1) * (dim % 7 + 1) * 0.031f + phase * 0.4f);
                    if(value_pattern == ValuePattern::Constant)
                    {
                        // Fixed along K, distinct per head/dimension. Multiple
                        // mantissas expose a gain that BF16(1.01) can hide for V=1.
                        constexpr std::array<float, 4> values{0.75f, -1.25f, 1.5f, -1.75f};
                        value = values[(dim + head) % values.size()] * (head % 2 == 0 ? 1 : -1);
                    }
                    else if(value_pattern == ValuePattern::Nonnegative)
                        value = std::abs(value);
                    const auto index = layout.SequenceOffset(batch, starts[batch], group) +
                                       head * layout.head_stride + row * layout.row_stride + dim;
                    data[index] = ck_tile::type_convert<Data>(value);
                }
    return data;
}

std::vector<float> Decode(const std::vector<Data>& data)
{
    std::vector<float> decoded(data.size());
    std::transform(data.begin(), data.end(), decoded.begin(), [](Data value) {
        return ck_tile::type_convert<float>(value);
    });
    return decoded;
}

// The prefill qr_tdm_pingpong keeps from qr_tdm_sched
// (gfx125_qr_tdm_pingpong_prefill_range in the codegen).
bool IsPingPongPrefill(const ForwardCase& c,
                       bool group,
                       std::size_t m128_blocks,
                       int num_cus,
                       const fmha_fwd_args& args)
{
    const int max_seqlen_q = args.max_seqlen_q;
    const std::size_t cus  = static_cast<std::size_t>(num_cus);
    // D64 and D192 split by the M128 grid alone, in batch and group mode and under any mask
    // (GFX125_QR_TDM_SCHED_GRID): qr_tdm_sched takes D64 under two blocks a CU, and D192 from
    // one block a CU up to under 1.25.
    if(c.dimension == 64)
        return 4 * m128_blocks >= 8 * cus;
    if(c.dimension == 192)
        return 4 * m128_blocks < 4 * cus || 4 * m128_blocks >= 5 * cus;
    // D128: what qr_tdm_pingpong keeps of qr_tdm_sched's mid-size grids.
    const bool masked = c.mask != mask_enum::no_mask;
    const int left    = c.window_size_left;
    const int right   = masked ? c.window_size_right : -1;
    if(m128_blocks >= 4 * cus && max_seqlen_q >= 2048)
        return true;
    if(left >= 0 && right >= 0 && left <= 256 - right)
        return true;
    if(group)
        return false;
    // Batch mode on a grid of fewer M128 blocks than CUs runs pingpong's M64 N128 tile.
    if(m128_blocks < cus && max_seqlen_q >= 128)
        return true;
    const std::size_t q_tiles = static_cast<std::size_t>(max_seqlen_q + 127) / 128;
    if(max_seqlen_q < 640 && m128_blocks / q_tiles >= 2 * cus)
        return true;
    const bool long_trips = left < 0 || (right == 0 && left + 1 >= 512);
    return masked && c.query_heads % c.kv_heads == 0 && (c.query_heads / c.kv_heads) % 4 == 0 &&
           long_trips;
}

// The selected instance's name; empty for the inputs that run qr_tdm_pingpong (queries
// below 128 rows, finite virtual sinks, IsPingPongPrefill), whose tile is its own choice.
std::string ExpectedKernel(const ForwardCase& c,
                           bool lse,
                           bool group,
                           std::size_t m128_blocks,
                           int num_cus,
                           const fmha_fwd_args& args)
{
    const int max_seqlen_q    = args.max_seqlen_q;
    const int value_dimension = c.dimension == 64 ? 64 : 128;
    const int n               = c.expected_n;
    // sched is specialized for a null sink.
    const bool use_scheduled =
        c.scheduled && !c.virtual_sink && !IsPingPongPrefill(c, group, m128_blocks, num_cus, args);
    if(!use_scheduled)
        return {};
    // Group-mode D64 and D128 scheduled N128 take the M64 tile when the M128 grid leaves CUs idle,
    // or fills each CU once with at least 2048 query rows; for D128 the latter only without a
    // sliding window (GFX125_D64_SCHED_M64_CONSTRAINT and GFX125_D128_SCHED_M64_CONSTRAINT in the
    // codegen). Batch mode has no M64 sched tile.
    const std::size_t cus = static_cast<std::size_t>(num_cus);
    const bool fill_once =
        m128_blocks <= cus && max_seqlen_q >= 2048 && (c.dimension == 64 || c.window_size_left < 0);
    const bool sched_m64 = group && (c.dimension == 64 || c.dimension == 128) && n == 128 &&
                           (m128_blocks < cus || fill_once);
    const int m      = sched_m64 ? 64 : 128;
    std::string name = "fmha_fwd_d" + std::to_string(c.dimension) + "_" + kDataType +
                       (group ? "_group_b" : "_batch_b") + std::to_string(m) + "x" +
                       std::to_string(n) + "x32x" + std::to_string(value_dimension) + "x32x" +
                       std::to_string(c.dimension) + "_r4x1x1_r4x1x1_w16x16x32_w16x16x32";
    const int occupancy = c.dimension == 64 ? 3 : c.expected_n == 64 ? 2 : 1;
    name += "_o" + std::to_string(occupancy) + "_qr_tdm_sched_vr_";
    if(c.dimension == 64)
    {
        const bool cumulative_k = c.pointers == SequencePointers::BatchCumulative ||
                                  c.pointers == SequencePointers::BatchCumulativeK;
        const bool cumulative_q = n == 128 && IsBatchCumulative(c.pointers);
        name += group || c.key_length % n != 0 || cumulative_k || cumulative_q ? "pssk" : "npad";
    }
    else
        name += group || c.dimension == 128 ? "psskddv" : "pddv";
    name += "_nlogits_nbias_";
    name += c.mask == mask_enum::no_mask ? "nmask" : "mask";
    name += lse ? "_lse" : "_nlse";
    return name + "_ndropout_nskip_nqscale_ntrload_nsink";
}

class QrTdmSchedForward : public ck_tile::test::Gfx125FmhaTest,
                          public ::testing::WithParamInterface<std::tuple<int, bool, ValuePattern>>
{
};

TEST_P(QrTdmSchedForward, GeneratedDispatcherAndIndependentFp32)
{
    const auto [case_index, lse, value_pattern] = GetParam();
    const auto& c                               = GetCase(case_index);
    SCOPED_TRACE(c.name);
    int device = 0;
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
    ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);
    ASSERT_GT(properties.multiProcessorCount, 0);
    const auto sequences      = MakeSequences(c, properties.multiProcessorCount);
    const int batch           = sequences.q_lengths.size();
    const int value_dimension = c.dimension == 64 ? 64 : 128;
    const Layout q_layout(batch,
                          c.query_heads,
                          sequences.physical_q_rows,
                          c.dimension,
                          c.bhsd,
                          sequences.group,
                          c.layout_padding);
    const Layout k_layout(batch,
                          c.kv_heads,
                          sequences.physical_k_rows,
                          c.dimension,
                          c.bhsd,
                          sequences.group,
                          c.layout_padding);
    const Layout v_layout(batch,
                          c.kv_heads,
                          sequences.physical_k_rows,
                          value_dimension,
                          c.bhsd,
                          sequences.group,
                          c.layout_padding);
    // 128 spare O rows per head/batch catch stores past seqlen_q.
    const Layout o_layout(batch,
                          c.query_heads,
                          sequences.physical_q_rows + 128,
                          value_dimension,
                          c.bhsd,
                          sequences.group,
                          c.layout_padding);
    const Layout lse_layout(
        batch, c.query_heads, sequences.physical_q_rows, 1, true, sequences.group);
    const auto q       = MakeInput(q_layout,
                             sequences.q_lengths,
                             sequences.q_starts,
                             c.query_heads,
                             c.dimension,
                             sequences.group,
                             0);
    const auto k       = MakeInput(k_layout,
                             sequences.k_lengths,
                             sequences.k_starts,
                             c.kv_heads,
                             c.dimension,
                             sequences.group,
                             1);
    const auto v       = MakeInput(v_layout,
                             sequences.k_lengths,
                             sequences.k_starts,
                             c.kv_heads,
                             value_dimension,
                             sequences.group,
                             2,
                             value_pattern);
    const auto q_float = Decode(q);
    const auto k_float = Decode(k);
    const auto v_float = Decode(v);
    const float nan    = std::numeric_limits<float>::quiet_NaN();
    std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
    std::vector<float> lse_data(lse_layout.elements, nan);
    ck_tile::DeviceMem q_device(q.size() * sizeof(Data)), k_device(k.size() * sizeof(Data)),
        v_device(v.size() * sizeof(Data)), o_device(o.size() * sizeof(Data)),
        lse_device(lse_data.size() * sizeof(float));
    q_device.ToDevice(q.data());
    k_device.ToDevice(k.data());
    v_device.ToDevice(v.data());
    o_device.ToDevice(o.data());
    lse_device.ToDevice(lse_data.data());
    ck_tile::DeviceMem q_starts_device(sequences.q_starts.size() * sizeof(int32_t)),
        k_starts_device(sequences.k_starts.size() * sizeof(int32_t)),
        q_lengths_device(sequences.q_lengths.size() * sizeof(int32_t)),
        k_lengths_device(sequences.k_lengths.size() * sizeof(int32_t)),
        q_cumulative_device(sequences.q_cumulative.size() * sizeof(int32_t)),
        k_cumulative_device(sequences.k_cumulative.size() * sizeof(int32_t));
    q_starts_device.ToDevice(sequences.q_starts.data());
    k_starts_device.ToDevice(sequences.k_starts.data());
    q_lengths_device.ToDevice(sequences.q_lengths.data());
    k_lengths_device.ToDevice(sequences.k_lengths.data());
    q_cumulative_device.ToDevice(sequences.q_cumulative.data());
    k_cumulative_device.ToDevice(sequences.k_cumulative.data());

    std::vector<float> sink_logits(c.query_heads);
    for(int head = 0; head < c.query_heads; ++head)
        // Keep the V=0 term large enough that omitting it fails even without LSE.
        sink_logits[head] = head % 2 == 0 ? 8.0f : 10.0f;
    std::optional<ck_tile::DeviceMem> sink_device;
    if(c.virtual_sink)
    {
        sink_device.emplace(sink_logits.size() * sizeof(float));
        sink_device->ToDevice(sink_logits.data());
    }

    fmha_fwd_args args{};
    std::string selected_kernel;
    args.selected_kernel_name = &selected_kernel;
    args.q_ptr                = q_device.GetDeviceBuffer();
    args.k_ptr                = k_device.GetDeviceBuffer();
    args.v_ptr                = v_device.GetDeviceBuffer();
    args.o_ptr                = o_device.GetDeviceBuffer();
    args.lse_ptr              = lse ? lse_device.GetDeviceBuffer() : nullptr;
    args.sink_ptr             = sink_device ? sink_device->GetDeviceBuffer() : nullptr;
    args.batch                = batch;
    args.nhead_q              = c.query_heads;
    args.nhead_k              = c.kv_heads;
    args.hdim_q               = c.dimension;
    args.hdim_v               = value_dimension;
    args.seqlen_q             = sequences.group ? sequences.q_starts.back() : c.query_length;
    args.seqlen_k             = sequences.group ? sequences.k_starts.back() : c.key_length;
    args.max_seqlen_q   = *std::max_element(sequences.q_lengths.begin(), sequences.q_lengths.end());
    args.scale_s        = 0.19f;
    args.stride_q       = q_layout.row_stride;
    args.stride_k       = k_layout.row_stride;
    args.stride_v       = v_layout.row_stride;
    args.stride_o       = o_layout.row_stride;
    args.nhead_stride_q = q_layout.head_stride;
    args.nhead_stride_k = k_layout.head_stride;
    args.nhead_stride_v = v_layout.head_stride;
    args.nhead_stride_o = o_layout.head_stride;
    args.nhead_stride_lse  = lse_layout.head_stride;
    args.batch_stride_q    = q_layout.batch_stride;
    args.batch_stride_k    = k_layout.batch_stride;
    args.batch_stride_v    = v_layout.batch_stride;
    args.batch_stride_o    = o_layout.batch_stride;
    args.batch_stride_lse  = lse_layout.batch_stride;
    args.mask_type         = static_cast<int>(c.mask);
    args.window_size_left  = c.window_size_left;
    args.window_size_right = c.mask == mask_enum::no_mask ? -1 : c.window_size_right;
    if(sequences.group)
    {
        args.seqstart_q_ptr = q_starts_device.GetDeviceBuffer();
        args.seqstart_k_ptr = k_starts_device.GetDeviceBuffer();
    }
    if(c.pointers == SequencePointers::PerSequence)
    {
        args.seqlen_q_ptr = q_lengths_device.GetDeviceBuffer();
        args.seqlen_k_ptr = k_lengths_device.GetDeviceBuffer();
    }
    if(c.pointers == SequencePointers::Cumulative ||
       c.pointers == SequencePointers::BatchCumulative)
    {
        args.cu_seqlen_q_ptr = q_cumulative_device.GetDeviceBuffer();
        args.cu_seqlen_k_ptr = k_cumulative_device.GetDeviceBuffer();
    }
    if(c.pointers == SequencePointers::BatchCumulativeQ)
        args.cu_seqlen_q_ptr = q_cumulative_device.GetDeviceBuffer();
    if(c.pointers == SequencePointers::BatchCumulativeK)
        args.cu_seqlen_k_ptr = k_cumulative_device.GetDeviceBuffer();
    const auto grid_blocks =
        static_cast<std::size_t>(batch) * c.query_heads * ((args.max_seqlen_q + 127) / 128);
    const int selector_begin =
        static_cast<int>(kCases.size() + kAdditionalCases.size() + kVirtualSinkCases.size());
    if(case_index >= selector_begin &&
       case_index < selector_begin + static_cast<int>(kSelectorCases.size()))
    {
        // All N128 predicates except average K are true; physical starts are packed.
        ASSERT_EQ(c.pointers, SequencePointers::Packed);
        ASSERT_TRUE(sequences.group);
        ASSERT_TRUE(c.scheduled);
        ASSERT_FALSE(c.virtual_sink);
        ASSERT_EQ(c.mask, mask_enum::no_mask);
        ASSERT_EQ(args.window_size_left, -1);
        ASSERT_EQ(args.window_size_right, -1);
        ASSERT_EQ(args.hdim_q, 192);
        ASSERT_EQ(args.hdim_v, 128);
        ASSERT_EQ(batch, 2);
        ASSERT_EQ(args.nhead_q, 2);
        ASSERT_EQ(args.nhead_k, 1);
        ASSERT_EQ(sequences.q_lengths, (std::vector<int32_t>{128, 63}));
        ASSERT_EQ(sequences.k_lengths, (std::vector<int32_t>{511, c.second_key_length}));
        ASSERT_EQ(sequences.q_starts, (std::vector<int32_t>{0, 128, 191}));
        ASSERT_EQ(sequences.k_starts, (std::vector<int32_t>{0, 511, args.seqlen_k}));
        ASSERT_EQ(sequences.q_starts, sequences.q_cumulative);
        ASSERT_EQ(sequences.k_starts, sequences.k_cumulative);
        ASSERT_EQ(args.seqlen_q, 191);
        ASSERT_EQ(args.max_seqlen_q, 128);
        ASSERT_EQ(args.seqlen_q_ptr, nullptr);
        ASSERT_EQ(args.seqlen_k_ptr, nullptr);
        ASSERT_EQ(args.cu_seqlen_q_ptr, nullptr);
        ASSERT_EQ(args.cu_seqlen_k_ptr, nullptr);
        ASSERT_NE(args.seqstart_q_ptr, nullptr);
        ASSERT_NE(args.seqstart_k_ptr, nullptr);
        ASSERT_EQ(grid_blocks, 4);
        ASSERT_LE(grid_blocks, static_cast<std::size_t>(properties.multiProcessorCount));
        ASSERT_EQ(args.seqlen_k, c.expected_n == 64 ? 512 * batch - 1 : 512 * batch);
        ASSERT_EQ(args.seqlen_k >= 512 * batch, c.expected_n == 128);
    }
    if(c.window_size_left >= 0)
    {
        ASSERT_TRUE(c.mask == mask_enum::mask_top_left || c.mask == mask_enum::mask_bottom_right);
        ASSERT_GT(c.query_length, 128);
        for(int sequence = 0; sequence < batch; ++sequence)
        {
            const int first_key = std::max(sequences.k_lengths[sequence] -
                                               sequences.q_lengths[sequence] - c.window_size_left,
                                           0);
            if(sequences.q_lengths[sequence] == sequences.k_lengths[sequence])
            {
                // A square causal window starts at K origin zero for the first Q tile.
                ASSERT_EQ(c.window_size_right, 0);
                ASSERT_EQ(first_key, 0);
            }
            else
            {
                // Rectangular coverage requires a nonzero first K tile at Q origin zero.
                ASSERT_EQ(c.mask, mask_enum::mask_bottom_right);
                ASSERT_GT((first_key / c.expected_n) * c.expected_n, 0);
            }
        }
        if(sequences.group)
        {
            ASSERT_GT(sequences.q_starts[1], sequences.q_lengths[0]);
            ASSERT_GT(sequences.k_starts[1], sequences.k_lengths[0]);
        }
    }
    if(c.square_causal)
    {
        ASSERT_TRUE(c.bhsd);
        ASSERT_GT(c.query_length, 128);
        ASSERT_LT(args.window_size_left, 0);
        ASSERT_EQ(args.window_size_right, 0);
        ASSERT_EQ(sequences.q_lengths, sequences.k_lengths);
        ASSERT_EQ(args.seqlen_q, args.seqlen_k);
    }
    if(c.scheduled && c.dimension == 192 && c.expected_n == 128)
    {
        ASSERT_GE(args.seqlen_k, 512 * (sequences.group ? batch : 1));
        ASSERT_EQ(args.seqlen_k_ptr, nullptr);
        ASSERT_EQ(args.cu_seqlen_k_ptr, nullptr);
        ASSERT_LE(grid_blocks, static_cast<std::size_t>(properties.multiProcessorCount));
        if(c.square_causal)
            ASSERT_TRUE(c.mask == mask_enum::mask_top_left ||
                        c.mask == mask_enum::mask_bottom_right);
        else
            ASSERT_EQ(c.mask, mask_enum::no_mask);
    }
    if(c.pointers == SequencePointers::AboveCuGrid)
    {
        // D192: every N128 predicate except grid<=CU is true. D64 and D128: every N128
        // predicate is true and only the M64 grid predicate fails. No fabricated maximum or
        // empty sequence is used to make this branch reachable.
        ASSERT_EQ(args.max_seqlen_q, c.query_length);
        ASSERT_EQ(args.seqlen_k, c.key_length * batch);
        ASSERT_EQ(args.seqlen_k_ptr, nullptr);
        ASSERT_EQ(args.cu_seqlen_k_ptr, nullptr);
        if(c.dimension == 192)
            ASSERT_EQ(c.mask, mask_enum::no_mask);
    }
    if(c.pointers == SequencePointers::AboveCuGrid ||
       c.pointers == SequencePointers::BatchAboveCuGrid)
    {
        const int num_cus  = properties.multiProcessorCount;
        const auto cus     = static_cast<std::size_t>(num_cus);
        const auto q_tiles = static_cast<std::size_t>((c.query_length + 127) / 128);
        ASSERT_EQ(grid_blocks, (cus / q_tiles + 1) * q_tiles);
        ASSERT_GT(grid_blocks, cus);
        // The grid stays qr_tdm_sched's (IsPingPongPrefill): D64 under two blocks a CU, D192
        // under 1.25 (any device of more than 8 CUs).
        if(c.dimension == 64)
            ASSERT_LT(grid_blocks, 2 * cus);
        if(c.dimension == 192)
            ASSERT_LT(4 * grid_blocks, 5 * cus);
        ASSERT_FALSE(IsPingPongPrefill(c, sequences.group, grid_blocks, num_cus, args));
    }
    fmha_fwd_traits traits{};
    traits.hdim_q        = c.dimension;
    traits.hdim_v        = value_dimension;
    traits.data_type     = kDataType;
    traits.is_group_mode = sequences.group;
    traits.is_v_rowmajor = true;
    traits.mask_type     = c.mask;
    traits.bias_type     = bias_enum::no_bias;
    traits.has_lse       = lse;
    traits.qscale_type   = quant_scale_enum::no_scale;
    // A runtime V=0 sink does not request compile-time real-prefix sink tokens.
    ASSERT_FALSE(traits.has_sink);
    const ck_tile::stream_config stream{nullptr, false, 1, 0, 1};
    const float result = fmha_fwd(traits, args, stream);
    std::cout << '\n'
              << "generated_dispatch case=" << c.name << " dtype=" << kDataType << " lse=" << lse
              << " value_pattern=" << static_cast<int>(value_pattern)
              << " cus=" << properties.multiProcessorCount
              << " selector_m128_blocks=" << grid_blocks << " actual_kernel=" << selected_kernel
              << '\n';
    ASSERT_GE(result, 0) << "Generated dispatcher has no supported instance";
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    const std::string expected_kernel =
        ExpectedKernel(c, lse, sequences.group, grid_blocks, properties.multiProcessorCount, args);
    if(expected_kernel.empty())
        ASSERT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;
    else
        ASSERT_EQ(selected_kernel, expected_kernel);
    o_device.FromDevice(o.data());
    if(lse)
        lse_device.FromDevice(lse_data.data());
    const auto o_float = Decode(o);

    std::vector<reference::Sequence> reference_sequences;
    std::vector<reference::Output> outputs;
    std::size_t logical_rows = 0;
    for(int sequence = 0; sequence < batch; ++sequence)
    {
        const auto query_offset =
            q_layout.SequenceOffset(sequence, sequences.q_starts[sequence], sequences.group);
        const auto key_offset =
            k_layout.SequenceOffset(sequence, sequences.k_starts[sequence], sequences.group);
        const auto value_offset =
            v_layout.SequenceOffset(sequence, sequences.k_starts[sequence], sequences.group);
        reference::Sequence input;
        input.q               = q_layout.View(q_float, query_offset);
        input.k               = k_layout.View(k_float, key_offset);
        input.v               = v_layout.View(v_float, value_offset);
        input.query_length    = sequences.q_lengths[sequence];
        input.key_length      = sequences.k_lengths[sequence];
        input.query_heads     = c.query_heads;
        input.kv_heads        = c.kv_heads;
        input.query_dimension = c.dimension;
        input.value_dimension = value_dimension;
        input.score_scale     = args.scale_s;
        if(c.virtual_sink)
            input.sink_logits = sink_logits;
        if(c.mask != mask_enum::no_mask)
        {
            // Signed causal/local intervals are independent of CK's mask implementation.
            const int alignment =
                c.mask == mask_enum::mask_bottom_right
                    ? sequences.k_lengths[sequence] - sequences.q_lengths[sequence]
                    : 0;
            input.is_masked = [alignment, left = c.window_size_left, right = c.window_size_right](
                                  std::size_t query, std::size_t key) {
                const auto center = static_cast<int64_t>(query) + alignment;
                const auto column = static_cast<int64_t>(key);
                return (left >= 0 && column < center - left) ||
                       (right >= 0 && column > center + right);
            };
        }
        logical_rows += input.query_length * input.query_heads;
        reference_sequences.push_back(std::move(input));
        const auto output_offset =
            o_layout.SequenceOffset(sequence, sequences.q_starts[sequence], sequences.group);
        reference::Output output{o_layout.View(o_float, output_offset), std::nullopt};
        if(lse)
        {
            const auto lse_offset =
                lse_layout.SequenceOffset(sequence, sequences.q_starts[sequence], sequences.group);
            output.lse = lse_layout.View(lse_data, lse_offset);
        }
        outputs.push_back(output);
    }
    // Empty sampled_query_rows means every logical row. The oracle retains FP32
    // softmax probabilities; it does not quantize P to match the device pipeline.
    const auto expected = reference::Compute(reference_sequences);
    const reference::AccuracyContract contract{
        std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7,
        static_cast<std::size_t>(c.virtual_sink ? 64 : c.expected_n)};
    const auto metrics = reference::Compare(reference_sequences, expected, outputs, {}, contract);
    std::cout << std::setprecision(10) << "independent_fp32 checked_rows=" << metrics.checked_rows
              << " checked_o=" << metrics.checked_elements
              << " checked_lse=" << metrics.checked_lse_rows
              << " max_o_error=" << metrics.max_abs_error
              << " min_row_cosine=" << metrics.min_row_cosine
              << " mean_row_cosine=" << metrics.mean_row_cosine
              << " relative_l2=" << metrics.relative_rms_error
              << " max_row_relative_l2=" << metrics.max_row_relative_l2
              << " max_head_gain=" << metrics.max_head_gain
              << " max_component_ratio=" << metrics.max_component_ratio
              << " component_mismatches=" << metrics.component_mismatch_count
              << " strict_passed=" << metrics.strict_passed
              << " contract_passed=" << metrics.contract_passed
              << " max_lse_error=" << metrics.max_lse_abs_error
              << " nonfinite_o=" << metrics.nonfinite_output_count
              << " invalid_lse=" << metrics.invalid_lse_count << " passed=" << metrics.passed
              << '\n';
    EXPECT_EQ(metrics.checked_rows, logical_rows);
    EXPECT_EQ(metrics.checked_elements, logical_rows * value_dimension);
    EXPECT_EQ(metrics.scanned_output_elements, logical_rows * value_dimension);
    EXPECT_EQ(metrics.checked_lse_rows, lse ? logical_rows : 0);
    EXPECT_EQ(metrics.scanned_lse_rows, lse ? logical_rows : 0);
    EXPECT_TRUE(metrics.passed);

    // O outside the logical rows must keep its NaN fill.
    std::vector<bool> logical_o(o_float.size(), false);
    for(int sequence = 0; sequence < batch; ++sequence)
    {
        const auto output_offset =
            o_layout.SequenceOffset(sequence, sequences.q_starts[sequence], sequences.group);
        for(int head = 0; head < c.query_heads; ++head)
            for(int row = 0; row < sequences.q_lengths[sequence]; ++row)
                for(int dim = 0; dim < value_dimension; ++dim)
                    logical_o[output_offset + head * o_layout.head_stride +
                              row * o_layout.row_stride + dim] = true;
    }
    std::size_t stray_o = 0;
    for(std::size_t i = 0; i < o_float.size(); ++i)
    {
        if(!logical_o[i] && !std::isnan(o_float[i]))
            ++stray_o;
    }
    EXPECT_EQ(stray_o, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    SmallGeneratedDispatch,
    QrTdmSchedForward,
    ::testing::Combine(
        ::testing::Range(0, kCaseCount),
        ::testing::Bool(),
        ::testing::Values(ValuePattern::Signed, ValuePattern::Constant, ValuePattern::Nonnegative)),
    [](const ::testing::TestParamInfo<QrTdmSchedForward::ParamType>& case_info) {
        return std::string{GetCase(std::get<0>(case_info.param)).name} +
               (std::get<1>(case_info.param) ? "Lse" : "NoLse") +
               (std::get<2>(case_info.param) == ValuePattern::Signed     ? "SignedV"
                : std::get<2>(case_info.param) == ValuePattern::Constant ? "ConstantV"
                                                                         : "NonnegativeV");
    });

} // namespace
