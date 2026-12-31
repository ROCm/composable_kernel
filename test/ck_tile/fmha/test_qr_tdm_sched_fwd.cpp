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
    int layout_padding      = 0;     // bit0: row pitch; bit1: head gap; bit2: batch gap
    bool sched_window       = false; // a window the dispatch gives to qr_tdm_sched
};

// Sixteen bounded inputs, each checked with and without LSE in both dtype binaries.
// Q127 must select qr_tdm_pingpong; every other input runs qr_tdm_sched on its exact instance
// where the dispatch gives it to qr_tdm_sched, else qr_tdm_pingpong (the kernel's name says).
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
    {"D192BottomRightK513N128",
     192,
     128,
     513,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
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
    {"D192GroupMultiMSquareCausalM64N64Bhsd",
     192,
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
    // Wide windows with a right side: the scheduled finite-window path (769 keys: the first
    // K tile at Q origin zero is past the K origin), D64 in either mode and D128 in group mode.
    // These must run qr_tdm_sched (sched_window).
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
     7,
     63,
     513,
     false,
     false,
     0,
     true},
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
     7,
     63,
     513,
     false,
     false,
     0,
     true},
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
     7,
     63,
     513,
     false,
     false,
     0,
     true},
    // D128 batch mode and D192 on a grid just above one M128 block a CU (the fewest batches
    // of one head that exceed the CU count): the scheduled dense, tail and finite-window
    // paths in batch mode.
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
    {"D192BatchPartialQBottomRightN128Bhsd",
     192,
     1000,
     1100,
     mask_enum::mask_bottom_right,
     true,
     2,
     1,
     SequencePointers::Batch,
     128},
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
    {"D192BatchAlignedTopLeftN128NoPad",
     192,
     512,
     1024,
     mask_enum::mask_top_left,
     false,
     2,
     1,
     SequencePointers::Batch,
     128},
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
// is 3 * (CU / 3 + 1) blocks, just above the CU count, and max_seqlen_q stays below the M64
// fill-once threshold): the M128xN128 scheduled tile walks several Q tiles of one group
// sequence, including the causal tile order. Batch mode needs no such case: it has no M64 tile,
// so its D64 / D128 N128 cases above already run M128 with up to eight Q tiles. A separate
// array: the cases above are addressed by index.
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

// D192 group-mode cached-prefix M64xN128 dispatch (m64_blocks <= cus), small-grid M64xN64
// causal/SWA dispatch, and retained N64 causal fallbacks. Unshadowed M128xN128 group causal
// coverage lives in D192GroupPackedUnshadowedM128N128 (256-CU) and
// D192GroupPacked96CuUnshadowedM128N128 (both 96-CU and 256-CU). Appended after earlier inputs so
// prior case indices stay stable.
constexpr std::array<ForwardCase, 5> kD192CausalSelectorCases{{
    {"D192GroupPackedBottomRightExtendN128",
     192,
     128,
     6500,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     128,
     6100},
    {"D192BatchBottomRightK511N64",
     192,
     128,
     511,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Batch,
     64},
    {"D192GroupGridAboveCuBottomRightN64",
     192,
     128,
     512,
     mask_enum::mask_bottom_right,
     false,
     1,
     1,
     SequencePointers::AboveCuGrid,
     64},
    {"D192GroupPerSequenceShortWindowM64N64",
     192,
     256,
     2048,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::PerSequence,
     64,
     true,
     511,
     0,
     192,
     1536},
    {"D192GroupPackedShortCausalM64N64",
     192,
     128,
     1024,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     64,
     true,
     -1,
     0,
     128,
     769},
}};

// D128 group-mode sparse long-K M64xN256 dispatch and M64xN128 sliding-window / sub-threshold-K
// fallbacks. Appended after all prior arrays so existing case indices remain unchanged.
constexpr std::array<ForwardCase, 10> kD128N256SelectorCases{{
    {"D128GroupPackedLongPrefixM64N256",
     128,
     128,
     8500,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     256,
     true,
     -1,
     0,
     128,
     8000},
    {"D128GroupPackedLongWindowM64N128",
     128,
     256,
     8500,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     2047,
     0,
     192,
     8000},
    {"D128GroupPackedMediumPrefixM64N256",
     128,
     128,
     4200,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     256,
     true,
     -1,
     0,
     128,
     4000},
    {"D128GroupPackedSubThresholdKM64N128",
     128,
     128,
     4096,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     128,
     4095},
    {"D64GroupPackedLongPrefixM64N256",
     64,
     128,
     4500,
     mask_enum::mask_bottom_right,
     false,
     2,
     1,
     SequencePointers::Packed,
     256,
     true,
     -1,
     0,
     128,
     4200},
    {"D64GroupPackedTwoWaveM64N256",
     64,
     2048,
     6500,
     mask_enum::mask_bottom_right,
     false,
     8,
     2,
     SequencePointers::Packed,
     256,
     true,
     -1,
     0,
     2048,
     6200},
    {"D192GroupPackedSparseLongKM64N128",
     192,
     512,
     4500,
     mask_enum::mask_bottom_right,
     false,
     2,
     2,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     512,
     4200},
    {"D192GroupPackedMultiWaveLongPrefixM128N96",
     192,
     1024,
     5200,
     mask_enum::mask_bottom_right,
     false,
     17,
     1,
     SequencePointers::Packed,
     96,
     true,
     -1,
     0,
     1,
     4200},
    {"D192GroupPackedUnshadowedM128N128",
     192,
     1536,
     6500,
     mask_enum::mask_bottom_right,
     false,
     8,
     2,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     1536,
     6500},
    {"D192BatchTwoWaveSquareCausalM128N128",
     192,
     4096,
     4096,
     mask_enum::mask_bottom_right,
     false,
     8,
     2,
     SequencePointers::Batch,
     128},
}};

// Dense (no_mask) long-K group cases with non-multiple K tails across all four new nmask tiles
// (D64 64x256, D128 64x256, D192 64x128, D192 128x96) plus an unshadowed D192 M128xN128 group
// causal case sized within one CU wave on both 96-CU and 256-CU devices (78 M128 blocks, 156 M64
// blocks, seqlen_k = 12,500 < 4 * 1664 * 2 = 13,312). Appended to preserve prior case indices.
constexpr std::array<ForwardCase, 5> kDenseLongKAndUnshadowedCases{{
    {"D64GroupPackedDenseM64N256",
     64,
     128,
     4301,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Packed,
     256,
     true,
     -1,
     0,
     100,
     4131},
    {"D128GroupPackedDenseM64N256",
     128,
     128,
     4301,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Packed,
     256,
     true,
     -1,
     0,
     100,
     4131},
    {"D192GroupPackedDenseM64N128",
     192,
     128,
     4301,
     mask_enum::no_mask,
     false,
     2,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     100,
     4131},
    {"D192GroupPackedDenseMultiWaveM128N96",
     192,
     1024,
     5201,
     mask_enum::no_mask,
     false,
     17,
     1,
     SequencePointers::Packed,
     96,
     true,
     -1,
     0,
     7,
     4291},
    {"D192GroupPacked96CuUnshadowedM128N128",
     192,
     1664,
     6500,
     mask_enum::mask_bottom_right,
     false,
     3,
     1,
     SequencePointers::Packed,
     128,
     true,
     -1,
     0,
     1664,
     6000},
}};

constexpr int kPreFollowupCaseCount = static_cast<int>(
    kCases.size() + kAdditionalCases.size() + kVirtualSinkCases.size() + kSelectorCases.size() +
    kPartialQueryCases.size() + kD64WideTileCases.size() + kD64ExpandedCases.size() +
    kSchedM128GridCases.size() + kSchedM128MultiTileCases.size());

constexpr int kCaseCount =
    static_cast<int>(kPreFollowupCaseCount + kD192CausalSelectorCases.size() +
                     kD128N256SelectorCases.size() + kDenseLongKAndUnshadowedCases.size());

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
    index -= static_cast<int>(kSchedM128GridCases.size());
    if(index < static_cast<int>(kSchedM128MultiTileCases.size()))
        return kSchedM128MultiTileCases[index];
    index -= static_cast<int>(kSchedM128MultiTileCases.size());
    if(index < static_cast<int>(kD192CausalSelectorCases.size()))
        return kD192CausalSelectorCases[index];
    index -= static_cast<int>(kD192CausalSelectorCases.size());
    if(index < static_cast<int>(kD128N256SelectorCases.size()))
        return kD128N256SelectorCases[index];
    return kDenseLongKAndUnshadowedCases[index - kD128N256SelectorCases.size()];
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
    // CU + 1 for one query tile.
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

// Parse bn0 from "_batch_b<bm0>x<bn0>x" or "_group_b<bm0>x<bn0>x" without matching bn1 ("x64x32x").
std::size_t ParseSelectedKeyTileSize(const std::string& kernel_name)
{
    auto pos = kernel_name.find("_batch_b");
    if(pos != std::string::npos)
        pos += std::string_view{"_batch_b"}.size();
    else
    {
        pos = kernel_name.find("_group_b");
        if(pos == std::string::npos)
            return 0u;
        pos += std::string_view{"_group_b"}.size();
    }
    const auto x1 = kernel_name.find('x', pos);
    if(x1 == std::string::npos)
        return 0u;
    const auto x2 = kernel_name.find('x', x1 + 1);
    if(x2 == std::string::npos)
        return 0u;
    return static_cast<std::size_t>(std::stoul(kernel_name.substr(x1 + 1, x2 - x1 - 1)));
}

// The qr_tdm_sched or qr_tdm_asm instance the input selects where the dispatch gives it to one of
// them (which pipeline ran is read from the selected kernel's name); empty for the inputs neither
// has an instance for (queries below 128 rows, finite virtual sinks). A host-side
// dispatch specification mirroring fmha_fwd.py for the GPU numeric suite; threshold mutation
// boundaries are independently tested in test_fmha_fwd_codegen.py.
std::string ExpectedSchedKernel(const ForwardCase& c,
                                bool lse,
                                bool group,
                                std::size_t m128_blocks,
                                std::size_t m64_blocks,
                                std::size_t m256_blocks,
                                int num_cus,
                                const fmha_fwd_args& args,
                                int batch,
                                int max_cluster = ck_tile::get_max_cluster_size())
{
    // sched is specialized for a null sink.
    if(!c.scheduled || c.virtual_sink)
        return {};
    const int seqlen_q        = args.seqlen_q;
    const int max_seqlen_q    = args.max_seqlen_q;
    const int seqlen_k        = args.seqlen_k;
    const int value_dimension = c.dimension == 64 ? 64 : 128;
    // Group-mode D64 and D128 scheduled N128 take the M64 tile when the M128 grid leaves CUs idle,
    // or fills each CU once with at least 2048 query rows (excluding sliding windows unless D64 K
    // is at most 2*max_q*batch without K length pointers). D192 scheduled N64 also takes M64 in
    // group mode on masked window_right==0 launches that leave CUs idle (SWA or short K) or fill
    // one M128 block per CU on short causal triangles <= 2048 rows.
    const std::size_t cus = static_cast<std::size_t>(num_cus);
    const bool has_k_ptrs =
        c.pointers == SequencePointers::PerSequence || c.pointers == SequencePointers::Cumulative;
    const bool dense_or_causal_unrestricted =
        c.mask == mask_enum::no_mask ||
        ((c.mask == mask_enum::mask_top_left || c.mask == mask_enum::mask_bottom_right) &&
         c.window_size_left < 0 && c.window_size_right == 0);
    const bool sched_m64_n256 = group && dense_or_causal_unrestricted && !has_k_ptrs &&
                                static_cast<long long>(seqlen_k) >= 4096LL * batch &&
                                ((c.dimension == 128 && m64_blocks <= cus &&
                                  static_cast<long long>(seqlen_k) >= 4LL * max_seqlen_q * batch) ||
                                 (c.dimension == 64 && m64_blocks <= 2 * cus &&
                                  static_cast<long long>(seqlen_k) >= 3LL * max_seqlen_q * batch));
    const bool sched_m64_d192_n128 = group && c.dimension == 192 && dense_or_causal_unrestricted &&
                                     !has_k_ptrs && m64_blocks <= cus &&
                                     static_cast<long long>(seqlen_k) >= 4096LL * batch &&
                                     static_cast<long long>(seqlen_k) >= 4LL * max_seqlen_q * batch;
    const bool has_any_cu_q =
        c.pointers == SequencePointers::Cumulative || IsBatchCumulative(c.pointers);
    const bool has_batch_q_ptr = c.pointers == SequencePointers::PerSequence;
    const bool sched_d192_m128_n128 =
        c.dimension == 192 && !has_k_ptrs &&
        static_cast<long long>(seqlen_k) >= 512LL * (group ? batch : 1) &&
        ((c.mask == mask_enum::no_mask && m128_blocks <= cus) ||
         ((c.mask == mask_enum::mask_top_left || c.mask == mask_enum::mask_bottom_right) &&
          c.window_size_left < 0 && c.window_size_right == 0 &&
          (m128_blocks <= cus ||
           (m128_blocks <= 2 * cus && max_seqlen_q >= 4096 && !has_any_cu_q &&
            (!group ? (!has_batch_q_ptr && seqlen_q == max_seqlen_q && seqlen_k == max_seqlen_q)
                    : (batch == 1 && seqlen_q == max_seqlen_q && seqlen_k == max_seqlen_q))))));
    const bool sched_d192_n96 = group && c.dimension == 192 && !sched_d192_m128_n128 &&
                                dense_or_causal_unrestricted && !has_k_ptrs &&
                                max_seqlen_q >= 128 && m128_blocks > cus &&
                                static_cast<long long>(seqlen_k) - seqlen_q >= 4096LL * batch;
    // bm0=64 tiles sort ahead of bm0=128 tiles in fmha_fwd.py, so check D192 M64xN64 before
    // M128xN128.
    const bool sched_m64_d192 =
        group && c.dimension == 192 && !sched_m64_d192_n128 &&
        (c.mask == mask_enum::mask_top_left || c.mask == mask_enum::mask_bottom_right) &&
        c.window_size_right == 0 &&
        ((m128_blocks < cus &&
          (c.window_size_left >= 0 ||
           (!has_k_ptrs && static_cast<long long>(seqlen_k) <= 6144LL * batch))) ||
         (m128_blocks <= cus && c.window_size_left < 0 && !has_k_ptrs && max_seqlen_q <= 2048 &&
          static_cast<long long>(seqlen_k) <= 2LL * max_seqlen_q * batch));
    const int base_n     = c.dimension == 192 && (c.expected_n == 128 || c.expected_n == 96) ? 64
                           : ((c.dimension == 64 || c.dimension == 128) && c.expected_n == 256)
                               ? 128
                               : c.expected_n;
    const int n          = sched_m64_n256         ? 256
                           : sched_m64_d192_n128  ? 128
                           : sched_m64_d192       ? 64
                           : sched_d192_m128_n128 ? 128
                           : sched_d192_n96       ? 96
                                                  : base_n;
    const bool fill_once = m128_blocks <= cus && max_seqlen_q >= 2048 &&
                           (c.mask == mask_enum::no_mask || c.window_size_left < 0 ||
                            (c.dimension == 64 && c.window_size_right == 0 &&
                             static_cast<long long>(c.window_size_left) <= 2LL * max_seqlen_q) ||
                            (c.dimension == 64 && !has_k_ptrs &&
                             static_cast<long long>(seqlen_k) <= 2LL * max_seqlen_q * batch));
    const bool sched_m64_n128 = group && (c.dimension == 64 || c.dimension == 128) && n == 128 &&
                                (m128_blocks < cus || fill_once);
    const bool sched_m64 =
        sched_m64_n256 || sched_m64_n128 || sched_m64_d192 || sched_m64_d192_n128;
    const bool has_cu_q_ptr = c.pointers == SequencePointers::Cumulative ||
                              c.pointers == SequencePointers::BatchCumulative ||
                              c.pointers == SequencePointers::BatchCumulativeQ;
    const bool has_cu_k_ptr = c.pointers == SequencePointers::Cumulative ||
                              c.pointers == SequencePointers::BatchCumulative ||
                              c.pointers == SequencePointers::BatchCumulativeK;
    const bool no_k_len_ptrs    = !has_k_ptrs && !has_cu_k_ptr;
    const long long group_scale = group ? batch : 1LL;
    const bool valid_gqa        = c.kv_heads > 0 && c.query_heads % c.kv_heads == 0;
    const int gqa_ratio         = valid_gqa ? (c.query_heads / c.kv_heads) : 0;
    const bool is_gfx1250       = ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0;
    // Mirror GFX125_D128_SCHED_M128_N256[_HC4]_CONSTRAINT and M128_N128_{HC4,ASM}_CONSTRAINT.
    const bool sched_d128_m128_n256 =
        is_gfx1250 && !sched_m64 && c.dimension == 128 && no_k_len_ptrs && max_seqlen_q >= 256 &&
        m256_blocks >= cus &&
        ((c.mask == mask_enum::no_mask &&
          (static_cast<long long>(seqlen_k) >= 16384LL * group_scale ||
           (static_cast<long long>(seqlen_k) >= 4096LL * group_scale && m256_blocks >= 2LL * cus) ||
           (static_cast<long long>(seqlen_k) >= 2048LL * group_scale && cus >= 256 &&
            m256_blocks >= 4LL * cus))) ||
         ((c.mask == mask_enum::mask_top_left || c.mask == mask_enum::mask_bottom_right) &&
          c.window_size_right == 0 &&
          (((c.window_size_left < 0 || c.window_size_left >= 8192) &&
            ((max_seqlen_q >= 32768 && static_cast<long long>(seqlen_q) >= 32768LL * group_scale &&
              static_cast<long long>(seqlen_k) >= 32768LL * group_scale) ||
             (max_seqlen_q >= 16384 && static_cast<long long>(seqlen_q) >= 16384LL * group_scale &&
              static_cast<long long>(seqlen_k) >= 16384LL * group_scale &&
              m256_blocks >= 2LL * cus) ||
             (max_seqlen_q >= 8192 && static_cast<long long>(seqlen_q) >= 8192LL * group_scale &&
              static_cast<long long>(seqlen_k) >= 8192LL * group_scale &&
              m256_blocks >= 12LL * cus))) ||
           (c.window_size_left < 0 && max_seqlen_q >= 2048 &&
            static_cast<long long>(seqlen_q) >= 2048LL * group_scale &&
            static_cast<long long>(seqlen_k) - static_cast<long long>(seqlen_q) >=
                6144LL * group_scale &&
            (cus != 256 || m256_blocks > 512)))));
    const int eff_sq       = (max_seqlen_q > 0) ? max_seqlen_q : seqlen_q;
    const bool m128n256_dq = sched_d128_m128_n256 &&
                             ck_tile::CanUseFmhaFwdAsmDoubleQ(true,
                                                              batch,
                                                              c.query_heads,
                                                              eff_sq,
                                                              value_dimension,
                                                              128,
                                                              128,
                                                              has_k_ptrs,
                                                              static_cast<std::uint32_t>(num_cus));
    const bool sched_d128_m128_n256_hc4 =
        sched_d128_m128_n256 && valid_gqa &&
        ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                              true,
                                              false,
                                              group,
                                              c.mask != mask_enum::no_mask,
                                              c.query_heads,
                                              gqa_ratio,
                                              eff_sq,
                                              seqlen_k,
                                              128,
                                              m128n256_dq,
                                              has_cu_q_ptr,
                                              has_cu_k_ptr,
                                              c.window_size_left,
                                              c.window_size_right,
                                              c.mask == mask_enum::mask_top_left,
                                              c.mask == mask_enum::mask_bottom_right,
                                              max_cluster)
            .valid();
    const bool sched_d128_m128_n128_asm =
        is_gfx1250 && !sched_m64 && !sched_d128_m128_n256 && c.dimension == 128 && no_k_len_ptrs &&
        (c.mask == mask_enum::no_mask ||
         ((c.mask == mask_enum::mask_top_left || c.mask == mask_enum::mask_bottom_right) &&
          c.window_size_right == 0));
    const bool sched_d128_m128_n128_hc4 =
        sched_d128_m128_n128_asm && valid_gqa &&
        ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                              false,
                                              true,
                                              group,
                                              c.mask != mask_enum::no_mask,
                                              c.query_heads,
                                              gqa_ratio,
                                              eff_sq,
                                              seqlen_k,
                                              128,
                                              false,
                                              has_cu_q_ptr,
                                              has_cu_k_ptr,
                                              c.window_size_left,
                                              c.window_size_right,
                                              c.mask == mask_enum::mask_top_left,
                                              c.mask == mask_enum::mask_bottom_right,
                                              max_cluster)
            .valid() &&
        !(!group && c.mask != mask_enum::no_mask && !has_cu_q_ptr && !has_cu_k_ptr &&
          ((c.window_size_left < 0 && c.window_size_right == 0 && seqlen_q == seqlen_k &&
            cus >= 256 &&
            static_cast<long long>(m128_blocks) == 2LL * static_cast<long long>(cus)) ||
           (c.bhsd && seqlen_q > 128 &&
            static_cast<long long>(batch) * c.query_heads >
                static_cast<long long>(ck_tile::FmhaFwdGlobalCausalConfig::kMaxBh)))) &&
        !(group && c.mask != mask_enum::no_mask && batch > 1 &&
          static_cast<long long>(batch) * c.query_heads <= static_cast<long long>(cus));
    const int m      = sched_m64 ? 64 : 128;
    const int eff_n  = sched_d128_m128_n256 ? 256 : n;
    const int warps  = 4;
    std::string name = "fmha_fwd_d" + std::to_string(c.dimension) + "_" + kDataType +
                       (group ? "_group_b" : "_batch_b") + std::to_string(m) + "x" +
                       std::to_string(eff_n) + "x32x" + std::to_string(value_dimension) + "x32x" +
                       std::to_string(c.dimension) + "_r" + std::to_string(warps) + "x1x1_r" +
                       std::to_string(warps) + "x1x1_w16x16x32_w16x16x32";
    const int occupancy    = c.dimension == 64 ? (eff_n == 256 ? 2 : 3)
                             : (eff_n == 64 || eff_n == 96 || sched_d128_m128_n128_asm) ? 2
                                                                                        : 1;
    const bool hc4         = sched_d128_m128_n256_hc4 || sched_d128_m128_n128_hc4;
    const bool runs_on_asm = sched_d128_m128_n256 || sched_d128_m128_n128_asm;
    name += "_o" + std::to_string(occupancy) + (hc4 ? "_hc4" : "") +
            (runs_on_asm ? "_qr_tdm_asm_vr_" : "_qr_tdm_sched_vr_");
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
    const auto m64_grid_blocks =
        static_cast<std::size_t>(batch) * c.query_heads * ((args.max_seqlen_q + 63) / 64);
    const auto m256_grid_blocks =
        static_cast<std::size_t>(batch) * c.query_heads * ((args.max_seqlen_q + 255) / 256);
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
        if(sequences.group && c.pointers != SequencePointers::Packed)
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
        // On >= 256-CU devices these cases stay within the N128 wave cap; on smaller partitions
        // (such as 96-CU) ExpectedSchedKernel verifies dispatch to the multi-wave N96/N64 fallback.
        if(properties.multiProcessorCount >= 256)
        {
            const std::size_t max_n128_blocks =
                (!sequences.group && args.max_seqlen_q >= 4096 && args.seqlen_q == args.seqlen_k)
                    ? 2u * static_cast<std::size_t>(properties.multiProcessorCount)
                    : static_cast<std::size_t>(properties.multiProcessorCount);
            ASSERT_LE(grid_blocks, max_n128_blocks);
        }
        if(c.mask != mask_enum::no_mask)
        {
            ASSERT_TRUE(c.mask == mask_enum::mask_top_left ||
                        c.mask == mask_enum::mask_bottom_right);
            ASSERT_LT(args.window_size_left, 0);
            ASSERT_EQ(args.window_size_right, 0);
        }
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
            ASSERT_TRUE(c.mask == mask_enum::no_mask || c.mask == mask_enum::mask_bottom_right);
    }
    if(c.pointers == SequencePointers::AboveCuGrid ||
       c.pointers == SequencePointers::BatchAboveCuGrid)
    {
        const auto cus     = static_cast<std::size_t>(properties.multiProcessorCount);
        const auto q_tiles = static_cast<std::size_t>((c.query_length + 127) / 128);
        ASSERT_EQ(grid_blocks, (cus / q_tiles + 1) * q_tiles);
        ASSERT_GT(grid_blocks, cus);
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
    // The pipeline that ran, from the kernel's name: qr_tdm_sched or qr_tdm_asm on its exact
    // instance, or qr_tdm_pingpong on a tile of its own choice. The cases on a grid above the CU
    // count are here to run the scheduled path.
    const bool ran_sched = selected_kernel.find("_qr_tdm_sched_") != std::string::npos ||
                           selected_kernel.find("_qr_tdm_asm_") != std::string::npos;
    if(ran_sched)
        ASSERT_EQ(selected_kernel,
                  ExpectedSchedKernel(c,
                                      lse,
                                      sequences.group,
                                      grid_blocks,
                                      m64_grid_blocks,
                                      m256_grid_blocks,
                                      properties.multiProcessorCount,
                                      args,
                                      batch));
    else
    {
        // Whichever tile qr_tdm_pingpong takes, the instance is the case's head dim, data type
        // and mode.
        ASSERT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;
        const std::string instance = "fmha_fwd_d" + std::to_string(c.dimension) + "_" + kDataType +
                                     (sequences.group ? "_group_b" : "_batch_b");
        ASSERT_EQ(selected_kernel.rfind(instance, 0), 0u) << selected_kernel;
    }
    if(c.pointers == SequencePointers::AboveCuGrid ||
       c.pointers == SequencePointers::BatchAboveCuGrid)
        ASSERT_TRUE(ran_sched) << selected_kernel;
    if(c.sched_window)
    {
        // The dispatch gives a window wider than qr_tdm_pingpong's to qr_tdm_sched: at D128 in
        // group mode on every grid of these 256-row queries, at D64 on a grid under two M128
        // blocks a CU (the case's eight blocks need a device of five CUs or more).
        if(c.dimension == 64 &&
           grid_blocks >= 2 * static_cast<std::size_t>(properties.multiProcessorCount))
            GTEST_SKIP() << "the case's grid fills this device's CUs twice over";
        ASSERT_TRUE(ran_sched) << selected_kernel;
    }
    o_device.FromDevice(o.data());
    if(lse)
        lse_device.FromDevice(lse_data.data());
    const auto o_float = Decode(o);

    std::vector<reference::Sequence> reference_sequences;
    std::vector<reference::Output> outputs;
    std::size_t logical_rows = 0;
    const int max_seqlen_k =
        *std::max_element(sequences.k_lengths.begin(), sequences.k_lengths.end());
    std::size_t total_logical_rows = 0;
    for(int sequence = 0; sequence < batch; ++sequence)
        total_logical_rows +=
            static_cast<std::size_t>(sequences.q_lengths[sequence]) * c.query_heads;
    // Preserve 100% exhaustive row checks on all pre-existing cases and small/medium inputs; on
    // newly added multi-thousand-token multi-head wave-threshold cases (> 50M row-key pairs per
    // run x 6 parameter combinations), check every WMMA/M64/M128 boundary and tail row per
    // 128-row query tile while still scanning 100% of output and LSE elements.
    const bool sample_tile_boundary_rows =
        case_index >= kPreFollowupCaseCount &&
        total_logical_rows * static_cast<std::size_t>(max_seqlen_k) > 50'000'000ULL;
    std::size_t expected_checked_rows = 0;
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
        if(sample_tile_boundary_rows)
        {
            const int q_len = sequences.q_lengths[sequence];
            for(int base = 0; base < q_len; base += 128)
            {
                // Cover first and last row of all 8 WMMA 16-row sub-tiles (Waves 0..3 x m_iter
                // 0..1) inside every 128-row block (and both M64 halves).
                for(int off : {0, 15, 16, 31, 32, 47, 48, 63, 64, 79, 80, 95, 96, 111, 112, 127})
                {
                    if(base + off < q_len)
                        input.sampled_query_rows.push_back(static_cast<std::size_t>(base + off));
                }
            }
            if(q_len >= 2)
                input.sampled_query_rows.push_back(static_cast<std::size_t>(q_len - 2));
            if(q_len >= 1)
                input.sampled_query_rows.push_back(static_cast<std::size_t>(q_len - 1));
            std::sort(input.sampled_query_rows.begin(), input.sampled_query_rows.end());
            input.sampled_query_rows.erase(
                std::unique(input.sampled_query_rows.begin(), input.sampled_query_rows.end()),
                input.sampled_query_rows.end());
            expected_checked_rows += input.sampled_query_rows.size() * input.query_heads;
        }
        else
        {
            expected_checked_rows += input.query_length * input.query_heads;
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
    const auto expected               = reference::Compute(reference_sequences);
    const std::size_t actual_key_tile = ParseSelectedKeyTileSize(selected_kernel);
    ASSERT_GT(actual_key_tile, 0u) << selected_kernel;
    // (qr_tdm_sched's key tile; qr_tdm_pingpong chooses the key tile separately. A grid sized
    // above this device's CUs may lie within 256.)
    if(ran_sched && c.pointers != SequencePointers::AboveCuGrid &&
       c.pointers != SequencePointers::BatchAboveCuGrid)
    {
        EXPECT_EQ(ParseSelectedKeyTileSize(ExpectedSchedKernel(c,
                                                               lse,
                                                               sequences.group,
                                                               grid_blocks,
                                                               m64_grid_blocks,
                                                               m256_grid_blocks,
                                                               256,
                                                               args,
                                                               batch)),
                  static_cast<std::size_t>(c.expected_n));
    }
    if(properties.multiProcessorCount >= 256 && ran_sched)
        EXPECT_EQ(actual_key_tile, static_cast<std::size_t>(c.expected_n));
    const reference::AccuracyContract contract{std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7,
                                               actual_key_tile};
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
    EXPECT_EQ(metrics.checked_rows, expected_checked_rows);
    EXPECT_EQ(metrics.checked_elements, expected_checked_rows * value_dimension);
    EXPECT_EQ(metrics.scanned_output_elements, logical_rows * value_dimension);
    EXPECT_EQ(metrics.checked_lse_rows, lse ? expected_checked_rows : 0);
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

    // On < 256-CU partitions (such as 96-CU DPX), also execute cases sized for 256-CU wave limits
    // under ScopedFmhaFwdTestTopologyOverride{256u, 8u} so their target expected_n tiles run on
    // GPU.
    if(properties.multiProcessorCount < 256 && ran_sched &&
       actual_key_tile != static_cast<std::size_t>(c.expected_n) &&
       value_pattern == ValuePattern::Signed)
    {
        ck_tile::ScopedFmhaFwdTestTopologyOverride guard_256cu{256u, 8u};
        std::vector<Data> o_256(o_layout.elements, ck_tile::type_convert<Data>(nan));
        std::vector<float> lse_256(lse_layout.elements, nan);
        o_device.ToDevice(o_256.data());
        lse_device.ToDevice(lse_256.data());
        selected_kernel.clear();
        const float result_256 = fmha_fwd(traits, args, stream);
        ASSERT_GE(result_256, 0.0f);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        const std::size_t key_tile_256 = ParseSelectedKeyTileSize(selected_kernel);
        if(selected_kernel.find("_qr_tdm_sched_") != std::string::npos)
            EXPECT_EQ(key_tile_256, static_cast<std::size_t>(c.expected_n)) << selected_kernel;
        o_device.FromDevice(o_256.data());
        if(lse)
            lse_device.FromDevice(lse_256.data());
        const auto o_float_256 = Decode(o_256);
        std::vector<reference::Output> outputs_256;
        outputs_256.reserve(batch);
        for(int sequence = 0; sequence < batch; ++sequence)
        {
            const auto output_offset =
                o_layout.SequenceOffset(sequence, sequences.q_starts[sequence], sequences.group);
            reference::Output out_256{o_layout.View(o_float_256, output_offset), std::nullopt};
            if(lse)
            {
                const auto lse_offset = lse_layout.SequenceOffset(
                    sequence, sequences.q_starts[sequence], sequences.group);
                out_256.lse = lse_layout.View(lse_256, lse_offset);
            }
            outputs_256.push_back(out_256);
        }
        const reference::AccuracyContract contract_256{
            std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, key_tile_256};
        const auto metrics_256 =
            reference::Compare(reference_sequences, expected, outputs_256, {}, contract_256);
        EXPECT_TRUE(metrics_256.passed);
        std::size_t stray_256 = 0;
        for(std::size_t i = 0; i < o_float_256.size(); ++i)
        {
            if(!logical_o[i] && !std::isnan(o_float_256[i]))
                ++stray_256;
        }
        EXPECT_EQ(stray_256, 0u);
    }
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

using QrTdmSchedWgpL2AndDualQ = ck_tile::test::Gfx125FmhaTest;

TEST_F(QrTdmSchedWgpL2AndDualQ, Group512Paired1024GqaAndPersistentDualQ)
{
    struct GroupGridScenario
    {
        const char* name;
        int dimension;
        int query_heads;
        int kv_heads;
        std::vector<int32_t> q_lengths;
        std::vector<int32_t> k_lengths;
        bool expect_dual_q_256cu;
        mask_enum mask = mask_enum::mask_bottom_right;
    };

    std::vector<int32_t> b64_q(64, 128);
    b64_q.back() = 90;
    std::vector<int32_t> b64_k(64, 512);
    b64_k.back() = 400;

    const std::array<GroupGridScenario, 10> scenarios{{
        {"D64Group512PairedWgpL2", 64, 16, 2, {2048, 1500}, {2048, 1800}, false},
        {"D64Group512M64N256WgpL2", 64, 8, 2, {2048, 1900}, {8192, 8192}, false},
        // D128 group-mode unrestricted causal without K-length pointers routes to occ=2
        // M128xN128 ASM (_o2_hc4_qr_tdm_asm_ when cluster-capable and batch == 1 or BH > num_cus,
        // otherwise unclustered _o2_qr_tdm_asm_), superseding C++ occ=1 persistent dual-Q
        // (D192 scenarios below continue to cover C++ persistent dual-Q and GroupWgpL2).
        {"D128Group1024T1GqaAsmHc4", 128, 16, 2, b64_q, b64_k, false},
        {"D128Group512SingleBatchAsmHc4", 128, 64, 1, {2048}, {2304}, false},
        // mask_enum::window_generic with (-1, 0) window falls through ASM to C++ b128x128_o1
        // and exercises D128 C++ persistent dual-Q end-to-end numerically on GPU.
        {"D128Group512SingleBatchCppDualQ",
         128,
         64,
         1,
         {2048},
         {2304},
         true,
         mask_enum::window_generic},
        {"D128Group512MultiBatchAsmHc1",
         128,
         16,
         2,
         {2048, 2048, 2048, 1900},
         {2048, 2048, 2048, 2048},
         false},
        {"D192Group512MultiBatchDualQ",
         192,
         16,
         16,
         {2048, 2048, 2048, 1900},
         {2048, 2048, 2048, 2048},
         true},
        {"D192Group1024MhaWgpL2",
         192,
         16,
         16,
         {2048, 2048, 2048, 1900},
         {4500, 4500, 4500, 4500},
         false},
        {"D192Group1024MhaN96WgpL2",
         192,
         16,
         16,
         {2048, 2048, 2048, 1900},
         {6500, 6500, 6500, 6500},
         false},
        {"D192Group512N96DualQ", 192, 64, 8, {2048}, {6500}, true},
    }};

    for(const auto& sc : scenarios)
    {
        for(bool lse : {false, true})
        {
            SCOPED_TRACE(std::string{sc.name} + (lse ? "_lse" : "_nlse"));
            const int batch           = static_cast<int>(sc.q_lengths.size());
            const int value_dimension = sc.dimension == 192 ? 128 : sc.dimension;
            const auto q_starts       = Starts(sc.q_lengths);
            const auto k_starts       = Starts(sc.k_lengths);
            const int physical_q_rows = q_starts.back();
            const int physical_k_rows = k_starts.back();

            const Layout q_layout(
                batch, sc.query_heads, physical_q_rows, sc.dimension, false, true);
            const Layout k_layout(batch, sc.kv_heads, physical_k_rows, sc.dimension, false, true);
            const Layout v_layout(
                batch, sc.kv_heads, physical_k_rows, value_dimension, false, true);
            const Layout o_layout(
                batch, sc.query_heads, physical_q_rows + 128, value_dimension, false, true);
            const Layout lse_layout(batch, sc.query_heads, physical_q_rows, 1, true, true);

            const auto q =
                MakeInput(q_layout, sc.q_lengths, q_starts, sc.query_heads, sc.dimension, true, 0);
            const auto k =
                MakeInput(k_layout, sc.k_lengths, k_starts, sc.kv_heads, sc.dimension, true, 1);
            const auto v =
                MakeInput(v_layout, sc.k_lengths, k_starts, sc.kv_heads, value_dimension, true, 2);
            const auto q_float = Decode(q);
            const auto k_float = Decode(k);
            const auto v_float = Decode(v);
            const float nan    = std::numeric_limits<float>::quiet_NaN();
            std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
            std::vector<float> lse_data(lse_layout.elements, nan);

            ck_tile::DeviceMem q_device(q.size() * sizeof(Data)), k_device(k.size() * sizeof(Data)),
                v_device(v.size() * sizeof(Data)), o_device(o.size() * sizeof(Data)),
                lse_device(lse_data.size() * sizeof(float)),
                q_starts_device(q_starts.size() * sizeof(int32_t)),
                k_starts_device(k_starts.size() * sizeof(int32_t));
            q_device.ToDevice(q.data());
            k_device.ToDevice(k.data());
            v_device.ToDevice(v.data());
            o_device.ToDevice(o.data());
            lse_device.ToDevice(lse_data.data());
            q_starts_device.ToDevice(q_starts.data());
            k_starts_device.ToDevice(k_starts.data());

            fmha_fwd_args args{};
            std::string selected_kernel;
            args.selected_kernel_name = &selected_kernel;
            args.q_ptr                = q_device.GetDeviceBuffer();
            args.k_ptr                = k_device.GetDeviceBuffer();
            args.v_ptr                = v_device.GetDeviceBuffer();
            args.o_ptr                = o_device.GetDeviceBuffer();
            args.lse_ptr              = lse ? lse_device.GetDeviceBuffer() : nullptr;
            args.seqstart_q_ptr       = q_starts_device.GetDeviceBuffer();
            args.seqstart_k_ptr       = k_starts_device.GetDeviceBuffer();
            args.batch                = batch;
            args.nhead_q              = sc.query_heads;
            args.nhead_k              = sc.kv_heads;
            args.hdim_q               = sc.dimension;
            args.hdim_v               = value_dimension;
            args.seqlen_q             = physical_q_rows;
            args.seqlen_k             = physical_k_rows;
            args.max_seqlen_q         = *std::max_element(sc.q_lengths.begin(), sc.q_lengths.end());
            args.scale_s              = 0.125f;
            args.stride_q             = q_layout.row_stride;
            args.stride_k             = k_layout.row_stride;
            args.stride_v             = v_layout.row_stride;
            args.stride_o             = o_layout.row_stride;
            args.nhead_stride_q       = q_layout.head_stride;
            args.nhead_stride_k       = k_layout.head_stride;
            args.nhead_stride_v       = v_layout.head_stride;
            args.nhead_stride_o       = o_layout.head_stride;
            args.nhead_stride_lse     = lse_layout.head_stride;
            args.mask_type            = static_cast<int>(sc.mask);
            args.window_size_left     = -1;
            args.window_size_right    = 0;

            fmha_fwd_traits traits{};
            traits.hdim_q        = sc.dimension;
            traits.hdim_v        = value_dimension;
            traits.data_type     = kDataType;
            traits.is_group_mode = true;
            traits.is_v_rowmajor = true;
            traits.mask_type     = sc.mask;
            traits.bias_type     = bias_enum::no_bias;
            traits.has_lse       = lse;
            traits.qscale_type   = quant_scale_enum::no_scale;

            const ck_tile::stream_config stream{nullptr, false, 1, 0, 1};
            const bool is_m64_n256 =
                std::string_view{sc.name}.find("M64N256") != std::string_view::npos;
            const char* expected_tile_256cu =
                is_m64_n256 ? "b64x256"
                : std::string_view{sc.name}.find("N96") != std::string_view::npos
                    ? "b128x96"
                    : (sc.dimension == 192 ? "b128x64" : "b128x128");
            const char* expected_tile_96cu =
                std::string_view{sc.name}.find("N96") != std::string_view::npos
                    ? "b128x96"
                    : (sc.dimension == 192 ? "b128x64" : "b128x128");
            const unsigned int expected_q_tiles = static_cast<unsigned int>(
                is_m64_n256 ? ((args.max_seqlen_q + 63) / 64) : ((args.max_seqlen_q + 127) / 128));

            auto assert_kargs_and_grids = [&](bool expect_256cu, bool expect_dual_q) {
                using Epilogue = ck_tile::Default2DEpilogue<
                    ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;
                if(sc.dimension == 64 && is_m64_n256)
                {
                    using Prob = typename ck_tile::test::
                        Model<64, true, true, false, Data, 256, 64, 64>::Problem;
                    using Kernel =
                        ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Prob>,
                                               Epilogue>;
                    auto [kargs_probe, grids_probe] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
                    EXPECT_EQ(kargs_probe.enable_256cu_wgp_l2, expect_256cu);
                    EXPECT_FALSE(kargs_probe.double_q_tiles);
                    EXPECT_EQ(grids_probe.y, expected_q_tiles);
                }
                else if(sc.dimension == 64)
                {
                    using Prob = typename ck_tile::test::
                        Model<64, true, true, false, Data, 128, 64, 128>::Problem;
                    using Kernel =
                        ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Prob>,
                                               Epilogue>;
                    auto [kargs_probe, grids_probe] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
                    EXPECT_EQ(kargs_probe.enable_256cu_wgp_l2, expect_256cu);
                    EXPECT_FALSE(kargs_probe.double_q_tiles);
                    EXPECT_EQ(grids_probe.y, expected_q_tiles);
                }
                else if(sc.dimension == 128 && sc.mask == mask_enum::window_generic)
                {
                    using Prob = typename ck_tile::test::
                        Model<128, true, true, false, Data, 128, 128, 128>::Problem;
                    using Kernel =
                        ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Prob>,
                                               Epilogue>;
                    auto [kargs_probe, grids_probe] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
                    EXPECT_EQ(kargs_probe.enable_256cu_wgp_l2, expect_256cu);
                    EXPECT_EQ(kargs_probe.double_q_tiles, expect_dual_q);
                    EXPECT_EQ(grids_probe.y,
                              expect_dual_q ? expected_q_tiles / 2u : expected_q_tiles);
                }
                else if(sc.dimension == 128)
                {
                    using Prob = typename ck_tile::test::
                        Model<128, true, true, false, Data, 128, 128, 128>::Problem;
                    using PolicyHc4 = ck_tile::FmhaTdmAsmPolicyFor<Prob, 4>;
                    using KernelHc4 = ck_tile::FmhaFwdKernel<
                        ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<Prob, PolicyHc4>,
                        Epilogue>;
                    using PolicyHc1 = ck_tile::FmhaTdmAsmPolicyFor<Prob, 1>;
                    using KernelHc1 = ck_tile::FmhaFwdKernel<
                        ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<Prob, PolicyHc1>,
                        Epilogue>;
                    const long long probe_num_cus = expect_256cu ? 256LL : 96LL;
                    const bool expect_hc4_probe =
                        ck_tile::GetFmhaFwdMaxClusterSize() >= 4 &&
                        !(batch > 1 &&
                          static_cast<long long>(batch) * sc.query_heads <= probe_num_cus);
                    if(expect_hc4_probe)
                    {
                        auto [kargs_probe, grids_probe] =
                            fmha_fwd_create_kargs_and_grids<KernelHc4>(args);
                        EXPECT_FALSE(kargs_probe.enable_256cu_wgp_l2);
                        EXPECT_FALSE(kargs_probe.double_q_tiles);
                        EXPECT_EQ(grids_probe.y, expected_q_tiles);
                    }
                    else
                    {
                        auto [kargs_probe, grids_probe] =
                            fmha_fwd_create_kargs_and_grids<KernelHc1>(args);
                        EXPECT_EQ(kargs_probe.enable_256cu_wgp_l2, expect_256cu);
                        EXPECT_EQ(kargs_probe.group_num_xcds,
                                  static_cast<uint8_t>(expect_256cu ? 8u : 3u));
                        EXPECT_FALSE(kargs_probe.double_q_tiles);
                        EXPECT_EQ(grids_probe.y, expected_q_tiles);
                    }
                }
                else if(std::string_view{sc.name}.find("N96") != std::string_view::npos)
                {
                    using Prob = typename ck_tile::test::
                        Model<192, true, true, false, Data, 96, 128, 128>::Problem;
                    using Kernel =
                        ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Prob>,
                                               Epilogue>;
                    auto [kargs_probe, grids_probe] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
                    EXPECT_EQ(kargs_probe.enable_256cu_wgp_l2, expect_256cu);
                    EXPECT_EQ(kargs_probe.double_q_tiles, expect_dual_q);
                    EXPECT_EQ(grids_probe.y,
                              expect_dual_q ? expected_q_tiles / 2u : expected_q_tiles);
                }
                else
                {
                    using Prob = typename ck_tile::test::
                        Model<192, true, true, false, Data, 64, 128, 128>::Problem;
                    using Kernel =
                        ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Prob>,
                                               Epilogue>;
                    auto [kargs_probe, grids_probe] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
                    EXPECT_EQ(kargs_probe.enable_256cu_wgp_l2, expect_256cu);
                    EXPECT_EQ(kargs_probe.double_q_tiles, expect_dual_q);
                    EXPECT_EQ(grids_probe.y,
                              expect_dual_q ? expected_q_tiles / 2u : expected_q_tiles);
                }
            };

            {
                ck_tile::ScopedFmhaFwdTestTopologyOverride guard_256cu_8xcc{256u, 8u};
                assert_kargs_and_grids(true, sc.expect_dual_q_256cu);
                const float elapsed = fmha_fwd(traits, args, stream);
                ASSERT_GE(elapsed, 0.0f);
                ASSERT_EQ(hipGetLastError(), hipSuccess);
                ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                EXPECT_NE(selected_kernel.find(expected_tile_256cu), std::string::npos)
                    << selected_kernel;
                const bool is_gfx1250 = ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0;
                const bool d128_group_hc4_256cu =
                    ck_tile::GetFmhaFwdMaxClusterSize() >= 4 &&
                    !(batch > 1 && static_cast<long long>(batch) * sc.query_heads <= 256LL);
                const char* expected_occ_tag_256cu =
                    sc.dimension == 128
                        ? ((!is_gfx1250 || sc.mask == mask_enum::window_generic)
                               ? "_o1_qr_tdm_sched_"
                               : (d128_group_hc4_256cu ? "_o2_hc4_qr_tdm_asm_" : "_o2_qr_tdm_asm_"))
                        : (sc.dimension == 64
                               ? (is_m64_n256 ? "_o2_qr_tdm_sched_" : "_o3_qr_tdm_sched_")
                               : "_o2_qr_tdm_sched_");
                EXPECT_NE(selected_kernel.find(expected_occ_tag_256cu), std::string::npos)
                    << selected_kernel;
            }

            o_device.FromDevice(o.data());
            if(lse)
                lse_device.FromDevice(lse_data.data());
            const auto o_float = Decode(o);

            std::vector<reference::Sequence> reference_sequences;
            std::vector<reference::Output> outputs;
            std::size_t sampled_total_rows = 0;
            std::size_t logical_rows       = 0;
            for(int seq = 0; seq < batch; ++seq)
            {
                reference::Sequence input;
                input.q = q_layout.View(q_float, q_layout.SequenceOffset(seq, q_starts[seq], true));
                input.k = k_layout.View(k_float, k_layout.SequenceOffset(seq, k_starts[seq], true));
                input.v = v_layout.View(v_float, v_layout.SequenceOffset(seq, k_starts[seq], true));
                input.query_length    = sc.q_lengths[seq];
                input.key_length      = sc.k_lengths[seq];
                input.query_heads     = sc.query_heads;
                input.kv_heads        = sc.kv_heads;
                input.query_dimension = sc.dimension;
                input.value_dimension = value_dimension;
                input.score_scale     = args.scale_s;
                const int alignment   = sc.k_lengths[seq] - sc.q_lengths[seq];
                input.is_masked       = [alignment](std::size_t query, std::size_t key) {
                    return static_cast<int64_t>(key) > static_cast<int64_t>(query) + alignment;
                };
                for(int row = 0; row < sc.q_lengths[seq]; row += 128)
                {
                    for(int off : {0, 16, 32, 48, 64, 80, 96, 112, 127})
                    {
                        if(row + off < sc.q_lengths[seq])
                            input.sampled_query_rows.push_back(static_cast<std::size_t>(row + off));
                    }
                }
                if(sc.q_lengths[seq] > 0)
                    input.sampled_query_rows.push_back(
                        static_cast<std::size_t>(sc.q_lengths[seq] - 1));
                std::sort(input.sampled_query_rows.begin(), input.sampled_query_rows.end());
                input.sampled_query_rows.erase(
                    std::unique(input.sampled_query_rows.begin(), input.sampled_query_rows.end()),
                    input.sampled_query_rows.end());
                sampled_total_rows += input.sampled_query_rows.size() * input.query_heads;
                logical_rows += input.query_length * input.query_heads;
                reference_sequences.push_back(std::move(input));

                reference::Output out{
                    o_layout.View(o_float, o_layout.SequenceOffset(seq, q_starts[seq], true)),
                    std::nullopt};
                if(lse)
                    out.lse = lse_layout.View(lse_data,
                                              lse_layout.SequenceOffset(seq, q_starts[seq], true));
                outputs.push_back(out);
            }

            const auto expected           = reference::Compute(reference_sequences);
            const std::size_t sc_key_tile = ParseSelectedKeyTileSize(selected_kernel);
            ASSERT_GT(sc_key_tile, 0u) << selected_kernel;
            const reference::AccuracyContract contract{
                std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, sc_key_tile};
            const auto metrics =
                reference::Compare(reference_sequences, expected, outputs, {}, contract);
            EXPECT_EQ(metrics.checked_rows, sampled_total_rows);
            EXPECT_EQ(metrics.scanned_output_elements, logical_rows * value_dimension);
            EXPECT_EQ(metrics.scanned_lse_rows, lse ? logical_rows : 0);
            EXPECT_TRUE(metrics.passed);

            std::vector<bool> logical_o(o_float.size(), false);
            for(int seq = 0; seq < batch; ++seq)
            {
                const auto output_offset = o_layout.SequenceOffset(seq, q_starts[seq], true);
                for(int head = 0; head < sc.query_heads; ++head)
                    for(int row = 0; row < sc.q_lengths[seq]; ++row)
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

            // Also verify the 96-CU / 3-XCC partition topology path (both dispatcher
            // get_num_cus() and kernel Kargs/grids) against the same FP32 reference.
            ck_tile::ScopedFmhaFwdTestTopologyOverride guard_96cu_3xcc{96u, 3u};
            assert_kargs_and_grids(false, false);
            std::fill(o.begin(), o.end(), ck_tile::type_convert<Data>(nan));
            std::fill(lse_data.begin(), lse_data.end(), nan);
            o_device.ToDevice(o.data());
            lse_device.ToDevice(lse_data.data());
            selected_kernel.clear();
            const float elapsed_96cu = fmha_fwd(traits, args, stream);
            ASSERT_GE(elapsed_96cu, 0.0f);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_NE(selected_kernel.find(expected_tile_96cu), std::string::npos)
                << selected_kernel;
            const bool is_gfx1250 = ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0;
            const bool d128_group_hc4_96cu =
                ck_tile::GetFmhaFwdMaxClusterSize() >= 4 &&
                !(batch > 1 && static_cast<long long>(batch) * sc.query_heads <= 96LL);
            const char* expected_occ_tag_96cu =
                sc.dimension == 128
                    ? ((!is_gfx1250 || sc.mask == mask_enum::window_generic)
                           ? "_o1_qr_tdm_sched_"
                           : (d128_group_hc4_96cu ? "_o2_hc4_qr_tdm_asm_" : "_o2_qr_tdm_asm_"))
                    : (sc.dimension == 64 ? "_o3_qr_tdm_sched_" : "_o2_qr_tdm_sched_");
            EXPECT_NE(selected_kernel.find(expected_occ_tag_96cu), std::string::npos)
                << selected_kernel;
            o_device.FromDevice(o.data());
            if(lse)
                lse_device.FromDevice(lse_data.data());
            const auto o_float_96cu = Decode(o);
            std::vector<reference::Output> outputs_96cu;
            outputs_96cu.reserve(batch);
            for(int seq = 0; seq < batch; ++seq)
            {
                reference::Output out_96{
                    o_layout.View(o_float_96cu, o_layout.SequenceOffset(seq, q_starts[seq], true)),
                    std::nullopt};
                if(lse)
                    out_96.lse = lse_layout.View(
                        lse_data, lse_layout.SequenceOffset(seq, q_starts[seq], true));
                outputs_96cu.push_back(out_96);
            }
            const std::size_t sc_key_tile_96cu = ParseSelectedKeyTileSize(selected_kernel);
            ASSERT_GT(sc_key_tile_96cu, 0u) << selected_kernel;
            const reference::AccuracyContract contract_96cu{
                std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, sc_key_tile_96cu};
            const auto metrics_96cu =
                reference::Compare(reference_sequences, expected, outputs_96cu, {}, contract_96cu);
            EXPECT_TRUE(metrics_96cu.passed);
            std::size_t stray_o_96cu = 0;
            for(std::size_t i = 0; i < o_float_96cu.size(); ++i)
            {
                if(!logical_o[i] && !std::isnan(o_float_96cu[i]))
                    ++stray_o_96cu;
            }
            EXPECT_EQ(stray_o_96cu, 0u);
        }
    }
}

template <typename Kernel>
struct GroupWgpL2KernelProbe
{
    static constexpr ck_tile::index_t kBlockSize = 32;

    struct Args
    {
        ck_tile::FmhaFwdTileIndex* out;
        typename Kernel::Kargs kargs;
    };

    CK_TILE_DEVICE void operator()(Args args) const
    {
        if(threadIdx.x != 0)
            return;
        const auto [q_tile, v_tile, head, batch] = Kernel::GetTileIndex(args.kargs);
        const ck_tile::index_t linear            = static_cast<ck_tile::index_t>(blockIdx.x) +
                                        static_cast<ck_tile::index_t>(gridDim.x) *
                                            (static_cast<ck_tile::index_t>(blockIdx.y) +
                                             static_cast<ck_tile::index_t>(gridDim.y) *
                                                 static_cast<ck_tile::index_t>(blockIdx.z));
        args.out[linear] = {q_tile, v_tile, head, batch};
    }
};

TEST_F(QrTdmSchedWgpL2AndDualQ, DeviceGroupWgpL2KernelGetTileIndexAndTopologyCache)
{
    // 1. Verify cached host topology query matches direct HIP queries without test overrides.
    ck_tile::ClearFmhaFwdTestTopologyOverride();
    EXPECT_FALSE(ck_tile::HasFmhaFwdTestTopologyOverride());
    const auto [cached_cus, cached_xccs] = ck_tile::get_num_cus_and_xccs();
    const auto [topo_cus, topo_xccs]     = ck_tile::GetFmhaFwdCuXccTopology();
    EXPECT_EQ(cached_cus, static_cast<std::uint32_t>(ck_tile::get_num_cus()));
    EXPECT_EQ(cached_xccs, static_cast<std::uint32_t>(ck_tile::get_num_xccs()));
    EXPECT_GE(cached_xccs, 1u);
    if(cached_cus >= 96u)
        EXPECT_GT(cached_xccs, 1u);
    EXPECT_EQ(topo_cus, cached_cus);
    EXPECT_EQ(topo_xccs, cached_xccs);
    EXPECT_TRUE(ck_tile::is_gfx125_supported());
    EXPECT_TRUE(ck_tile::IsFmhaFwdGfx125Supported());

    // Verify stream-aware topology/device-name resolution across default stream tokens and a
    // concrete HIP stream on the current device without leaving sticky HIP errors (multi-GPU peer
    // streams are covered in PeerDeviceStreamTopologyResolution).
    for(hipStream_t default_tok :
        {static_cast<hipStream_t>(nullptr), hipStreamLegacy, hipStreamPerThread})
    {
        EXPECT_EQ(ck_tile::GetFmhaFwdCuXccTopology(default_tok),
                  std::make_pair(cached_cus, cached_xccs));
        EXPECT_TRUE(ck_tile::IsFmhaFwdGfx125Supported(default_tok));
        EXPECT_EQ(ck_tile::get_device_name(default_tok), ck_tile::get_device_name());
        EXPECT_EQ(hipGetLastError(), hipSuccess);
    }
    {
        hipStream_t concrete_stream = nullptr;
        ASSERT_EQ(hipStreamCreate(&concrete_stream), hipSuccess);
        EXPECT_EQ(ck_tile::GetFmhaFwdCuXccTopology(concrete_stream),
                  std::make_pair(cached_cus, cached_xccs));
        EXPECT_TRUE(ck_tile::IsFmhaFwdGfx125Supported(concrete_stream));
        EXPECT_EQ(ck_tile::get_device_name(concrete_stream), ck_tile::get_device_name());
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipStreamDestroy(concrete_stream), hipSuccess);
    }

    using Epilogue =
        ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;
    alignas(16) char dummy_buf[64]{};
    int32_t dummy_starts[65]{};
    constexpr std::size_t kMaxProbeWgs = 1024u;
    ck_tile::DeviceMem out_dev(kMaxProbeWgs * sizeof(ck_tile::FmhaFwdTileIndex));

    auto make_group_args = [&](int dim, int b, int h, int hkv, int max_q, int sk) {
        const int dv = dim == 192 ? 128 : dim;
        fmha_fwd_args a{};
        a.q_ptr = a.k_ptr = a.v_ptr = a.o_ptr = dummy_buf;
        a.seqstart_q_ptr = a.seqstart_k_ptr = dummy_starts;
        a.batch                             = b;
        a.nhead_q                           = h;
        a.nhead_k                           = hkv;
        a.hdim_q                            = dim;
        a.hdim_v                            = dv;
        a.seqlen_q                          = b * max_q;
        a.seqlen_k                          = sk;
        a.max_seqlen_q                      = max_q;
        a.stride_q                          = h * dim;
        a.stride_k                          = hkv * dim;
        a.stride_v                          = hkv * dv;
        a.stride_o                          = h * dv;
        a.nhead_stride_q = a.nhead_stride_k = dim;
        a.nhead_stride_v = a.nhead_stride_o = dv;
        a.mask_type                         = static_cast<int>(mask_enum::mask_bottom_right);
        a.window_size_left                  = -1;
        a.window_size_right                 = 0;
        return a;
    };

    auto run_probe = [&](auto kernel_tag, fmha_fwd_args a, std::uint32_t cus, std::uint32_t xccs) {
        using Kernel = decltype(kernel_tag);
        using Probe  = GroupWgpL2KernelProbe<Kernel>;
        ck_tile::ScopedFmhaFwdTestTopologyOverride guard{cus, xccs};
        auto [kargs, grids] = fmha_fwd_create_kargs_and_grids<Kernel>(a);
        if constexpr(!Kernel::kSupportsGroupWgpL2)
        {
            EXPECT_FALSE(kargs.enable_256cu_wgp_l2);
            if(cus == 256u && xccs == 8u)
                kargs.enable_256cu_wgp_l2 = true;
        }
        const std::size_t total = static_cast<std::size_t>(grids.x) * grids.y * grids.z;
        [&]() { ASSERT_LE(total, kMaxProbeWgs); }();
        if(::testing::Test::HasFatalFailure())
            return std::vector<ck_tile::FmhaFwdTileIndex>(total);
        const typename Probe::Args pargs{
            static_cast<ck_tile::FmhaFwdTileIndex*>(out_dev.GetDeviceBuffer()), kargs};
        ck_tile::launch_kernel(
            ck_tile::stream_config{nullptr, false, 0},
            ck_tile::make_kernel<1, ck_tile::gfx125_t>(Probe{}, grids, dim3(32), 0, pargs));
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        std::vector<ck_tile::FmhaFwdTileIndex> host_out(total);
        out_dev.FromDevice(host_out.data(), total * sizeof(ck_tile::FmhaFwdTileIndex));
        return host_out;
    };

    auto expect_bijection =
        [](const std::vector<ck_tile::FmhaFwdTileIndex>& mapped, int b, int h, int t) {
            ASSERT_EQ(mapped.size(), static_cast<std::size_t>(b * h * t));
            std::vector<int> seen(mapped.size(), 0);
            for(const auto& m : mapped)
            {
                ASSERT_GE(m.q_tile, 0);
                ASSERT_LT(m.q_tile, t);
                ASSERT_EQ(m.v_tile, 0);
                ASSERT_GE(m.head, 0);
                ASSERT_LT(m.head, h);
                ASSERT_GE(m.batch, 0);
                ASSERT_LT(m.batch, b);
                ++seen[static_cast<std::size_t>((m.batch * h + m.head) * t + m.q_tile)];
            }
            for(int c : seen)
                EXPECT_EQ(c, 1);
        };

    // 2. Single-wave 512-WG D64 M64xN256 (152 KiB <= 160 KiB): Kernel::GetTileIndex must take
    //    GroupWgpL2 at 256 CU / 8 XCC (complementary Q tiles on same (batch, head)) and fall back
    //    to Path::Grid at 96 CU / 3 XCC or with a finite sliding window.
    {
        using Prob =
            typename ck_tile::test::Model<64, true, true, false, Data, 256, 64, 64>::Problem;
        using Kernel =
            ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<Prob>, Epilogue>;
        const auto base_args  = make_group_args(64, 2, 8, 2, 2048, 16384); // B=2, H=8, T=32 -> 512
        const auto mapped_256 = run_probe(Kernel{}, base_args, 256u, 8u);
        expect_bijection(mapped_256, 2, 8, 32);
        for(int l : {0, 7, 64, 255})
        {
            EXPECT_EQ(mapped_256[l].batch, mapped_256[l + 256].batch);
            EXPECT_EQ(mapped_256[l].head, mapped_256[l + 256].head);
            EXPECT_EQ(mapped_256[l].q_tile + mapped_256[l + 256].q_tile, 31);
        }
        const auto mapped_96 = run_probe(Kernel{}, base_args, 96u, 3u);
        expect_bijection(mapped_96, 2, 8, 32);
        EXPECT_EQ(mapped_96[0].batch, 0);
        EXPECT_EQ(mapped_96[256].batch, 1); // Path::Grid: L=256 advances z=batch from 0 to 1
        // 96-CU / 3-XCC falls back from GroupWgpL2 to plain Path::Grid (independent 3-XCC pow2
        // swizzle suppression without narrow-head masking is verified in htd_gqa_96 below).
        for(int l = 0; l < 8; ++l)
            EXPECT_EQ(mapped_96[l].head, l);

        auto win_args             = base_args;
        win_args.window_size_left = 128;
        const auto mapped_win     = run_probe(Kernel{}, win_args, 256u, 8u);
        EXPECT_EQ(mapped_win[0].batch, 0);
        EXPECT_EQ(mapped_win[256].batch, 1);
        // 8-XCC finite window on D64 THD (OHeadBytes = 128 < 256 B) with HKV=2 < 8 falls back from
        // GroupWgpL2 to plain Path::Grid without kv_head swizzle to avoid cross-XCD false sharing.
        for(int l = 0; l < 8; ++l)
            EXPECT_EQ(mapped_win[l].head, l);
    }

    // 3. Multi-wave 1024-WG D128 M128xN128 (D128SingleTileGqa: B=64, H=16, HKV=2, T=1) and
    //    D192 M128xN96 (D192M128MultiTile: B=4, H=16, HKV=16, T=16): verify Kernel::GetTileIndex
    //    wires kGroupMultiWave on GPU rather than falling back to Path::Grid.
    {
        using D128Prob =
            typename ck_tile::test::Model<128, true, true, false, Data, 128, 128, 128>::Problem;
        using D128Kernel =
            ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<D128Prob>, Epilogue>;
        const auto d128_args  = make_group_args(128, 64, 16, 2, 128, 32768);
        const auto mapped_128 = run_probe(D128Kernel{}, d128_args, 256u, 8u);
        expect_bijection(mapped_128, 64, 16, 1);
        for(int l : {0, 7, 128, 512, 767})
        {
            EXPECT_EQ(mapped_128[l].batch, mapped_128[l + 256].batch);
            EXPECT_EQ(mapped_128[l].head / 8, mapped_128[l + 256].head / 8);
            EXPECT_EQ(mapped_128[l + 256].head - mapped_128[l].head, 4);
        }
        // Finite window on D128 THD (OHeadBytes = 256 >= 256 B) with HKV=2 falls back from
        // GroupWgpL2 to Path::Grid + kv_head swizzle.
        auto d128_win_args             = d128_args;
        d128_win_args.window_size_left = 128;
        const auto mapped_128_win      = run_probe(D128Kernel{}, d128_win_args, 256u, 8u);
        expect_bijection(mapped_128_win, 64, 16, 1);
        for(int l = 0; l < 16; ++l)
            EXPECT_EQ(mapped_128_win[l].head / 8, l % 2);

        using D192N96Prob =
            typename ck_tile::test::Model<192, true, true, false, Data, 96, 128, 128>::Problem;
        using D192N96Kernel =
            ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<D192N96Prob>, Epilogue>;
        const auto d192_args  = make_group_args(192, 4, 16, 16, 2048, 26000);
        const auto mapped_192 = run_probe(D192N96Kernel{}, d192_args, 256u, 8u);
        expect_bijection(mapped_192, 4, 16, 16);
        for(int l : {0, 7, 128, 512, 767})
        {
            EXPECT_EQ(mapped_192[l].batch, mapped_192[l + 256].batch);
            EXPECT_EQ(mapped_192[l].head, mapped_192[l + 256].head);
            EXPECT_EQ(mapped_192[l].q_tile + mapped_192[l + 256].q_tile, 15);
        }
    }

    // 4. Excluded tiles: read-first D64 M128xN64 and 172 KiB (> 160 KiB) D192 M128xN128 must keep
    //    enable_256cu_wgp_l2 false in MakeKargs and retain Path::Grid on GPU even when forced true.
    {
        using D128Prob =
            typename ck_tile::test::Model<128, true, true, false, Data, 128, 128, 128>::Problem;
        using D128Kernel =
            ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<D128Prob>, Epilogue>;
        const auto dual_q_args = make_group_args(128, 1, 64, 8, 2048, 2048);
        if(cached_cus == 256u && cached_xccs == 8u)
        {
            auto [prod_kargs, prod_grids] =
                fmha_fwd_create_kargs_and_grids<D128Kernel>(dual_q_args);
            EXPECT_FALSE(ck_tile::HasFmhaFwdTestTopologyOverride());
            EXPECT_TRUE(prod_kargs.enable_256cu_wgp_l2);
            EXPECT_TRUE(prod_kargs.double_q_tiles);
            EXPECT_EQ(prod_grids.y, 8u);
        }
        {
            ck_tile::ScopedFmhaFwdTestTopologyOverride guard_non_gfx125{256u, 8u, false};
            auto [neg_kargs, neg_grids] = fmha_fwd_create_kargs_and_grids<D128Kernel>(dual_q_args);
            EXPECT_FALSE(neg_kargs.enable_256cu_wgp_l2);
            EXPECT_FALSE(neg_kargs.double_q_tiles);
            EXPECT_EQ(neg_grids.y, 16u);
        }

        using D64N64Prob =
            typename ck_tile::test::Model<64, true, true, false, Data, 64, 64, 128>::Problem;
        using D64N64Kernel =
            ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<D64N64Prob>, Epilogue>;
        // D64 THD (OHeadBytes = 128 < 256 B GL2C line) with HKV=2 < 8 keeps plain Path::Grid so
        // adjacent 128 B output heads do not trigger cross-XCD 256 B false sharing.
        const auto d64_n64 = run_probe(
            D64N64Kernel{}, make_group_args(64, 2, 16, 2, 2048, 4096), 256u, 8u); // 2*16*16 = 512
        expect_bijection(d64_n64, 2, 16, 16);
        EXPECT_EQ(d64_n64[0].batch, 0);
        EXPECT_EQ(d64_n64[256].batch, 1);
        for(int l = 0; l < 16; ++l)
            EXPECT_EQ(d64_n64[l].head, l);

        // D64 THD with HKV=8 >= 8 activates kv_head swizzle: XCD x owns kv_head == x and both
        // adjacent heads (2k, 2k + 1) of every 256 B output line land on the same XCD.
        const auto d64_n64_kv8 = run_probe(
            D64N64Kernel{}, make_group_args(64, 1, 32, 8, 2048, 2048), 256u, 8u); // 1*32*16 = 512
        expect_bijection(d64_n64_kv8, 1, 32, 16);
        std::array<int, 32> d64_kv8_xcd{};
        d64_kv8_xcd.fill(-1);
        for(int l = 0; l < 32; ++l)
        {
            EXPECT_EQ(d64_n64_kv8[l].head / 4, l % 8);
            d64_kv8_xcd[static_cast<std::size_t>(d64_n64_kv8[l].head)] = l % 8;
        }
        for(std::size_t h = 0; h < 32; h += 2)
        {
            EXPECT_GE(d64_kv8_xcd[h], 0);
            EXPECT_EQ(d64_kv8_xcd[h], d64_kv8_xcd[h + 1]);
        }

        // 4-XCC (128-CU) runtime XCC count check: D64 THD with HKV=4 >= 4 activates kv_head
        // swizzle on 4-XCC (unlike 8-XCC), while HKV=2 < 4 stays on plain Path::Grid.
        const auto d64_4xcc_kv4 =
            run_probe(D64N64Kernel{}, make_group_args(64, 2, 16, 4, 2048, 4096), 128u, 4u);
        expect_bijection(d64_4xcc_kv4, 2, 16, 16);
        std::array<int, 16> d64_4xcc_xcd{};
        d64_4xcc_xcd.fill(-1);
        for(int l = 0; l < 16; ++l)
        {
            EXPECT_EQ(d64_4xcc_kv4[l].head / 4, l % 4);
            d64_4xcc_xcd[static_cast<std::size_t>(d64_4xcc_kv4[l].head)] = l % 4;
        }
        for(std::size_t h = 0; h < 16; h += 2)
        {
            EXPECT_GE(d64_4xcc_xcd[h], 0);
            EXPECT_EQ(d64_4xcc_xcd[h], d64_4xcc_xcd[h + 1]);
        }
        const auto d64_4xcc_kv2 =
            run_probe(D64N64Kernel{}, make_group_args(64, 2, 16, 2, 2048, 4096), 128u, 4u);
        expect_bijection(d64_4xcc_kv2, 2, 16, 16);
        for(int l = 0; l < 16; ++l)
            EXPECT_EQ(d64_4xcc_kv2[l].head, l);

        using D192N128Prob =
            typename ck_tile::test::Model<192, true, true, false, Data, 128, 128, 128>::Problem;
        using D192N128Kernel =
            ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<D192N128Prob>,
                                   Epilogue>;
        const auto d192_n128 =
            run_probe(D192N128Kernel{}, make_group_args(192, 2, 16, 2, 2048, 8192), 256u, 8u);
        expect_bijection(d192_n128, 2, 16, 16);
        EXPECT_EQ(d192_n128[0].batch, 0);
        EXPECT_EQ(d192_n128[256].batch, 1);
        // Excluded from GroupWgpL2 (172 KiB LDS), yet still gets Path::Grid + KV-head swizzle
        // (H=16, HKV=2 -> even L maps to kv=0, odd L maps to kv=1).
        for(int l = 0; l < 16; ++l)
            EXPECT_EQ(d192_n128[l].head / 8, l % 2);

        // 5. Large (>1024-WG) group-mode HTD (is_bhsd=true) fallback must bypass un-remapped
        //    Path::HeadMajor (which aliases tile % 8 with XCD = L % 8) and keep Path::Grid +
        //    GQA kv_head swizzle for both MHA (B=32, H=8, Q=16 -> 4096 WGs) and GQA (B=2,
        //    H=32/8, Q=32 -> 2048 WGs).
        auto make_group_htd_args = [&](int dim, int b, int h, int hkv, int max_q, int total_k) {
            auto a           = make_group_args(dim, b, h, hkv, max_q, total_k);
            const int dv     = dim == 192 ? 128 : dim;
            a.stride_q       = dim;
            a.stride_k       = dim;
            a.stride_v       = dv;
            a.stride_o       = dv;
            a.nhead_stride_q = b * max_q * dim;
            a.nhead_stride_k = total_k * dim;
            a.nhead_stride_v = total_k * dv;
            a.nhead_stride_o = b * max_q * dv;
            return a;
        };
        // D64 HTD (is_bhsd = true) with HKV=2 still activates kv_head swizzle because output heads
        // are separated by total_q * 128 B and never share a 256 B GL2C line.
        const auto d64_n64_htd =
            run_probe(D64N64Kernel{}, make_group_htd_args(64, 2, 16, 2, 2048, 4096), 256u, 8u);
        expect_bijection(d64_n64_htd, 2, 16, 16);
        for(int l = 0; l < 16; ++l)
        {
            EXPECT_EQ(d64_n64_htd[l].q_tile, 15);
            EXPECT_EQ(d64_n64_htd[l].head / 8, l % 2);
        }

        // 192-CU / 6-XCC HTD launch: bypasses Path::HeadMajor (q_tile=15) while disabling swizzle.
        const auto d64_n64_htd_6xcc =
            run_probe(D64N64Kernel{}, make_group_htd_args(64, 2, 16, 2, 2048, 4096), 192u, 6u);
        expect_bijection(d64_n64_htd_6xcc, 2, 16, 16);
        for(int l = 0; l < 16; ++l)
        {
            EXPECT_EQ(d64_n64_htd_6xcc[l].q_tile, 15);
            EXPECT_EQ(d64_n64_htd_6xcc[l].head, l);
        }

        // Single-XCD (group_num_xcds == 1) and unknown/disabled (group_num_xcds == 0 via
        // non-gfx125 override) HTD launches must retain Path::HeadMajor rather than taking
        // MapFmhaFwdWorkgroup's multi-XCD Path::Grid bypass (for T=16, HeadMajor assigns l=1 to
        // q_tile=14, head=0).
        {
            const auto d64_n64_htd_1xcc =
                run_probe(D64N64Kernel{}, make_group_htd_args(64, 2, 16, 2, 2048, 4096), 32u, 1u);
            expect_bijection(d64_n64_htd_1xcc, 2, 16, 16);
            EXPECT_EQ(d64_n64_htd_1xcc[0].q_tile, 15);
            EXPECT_EQ(d64_n64_htd_1xcc[0].head, 0);
            EXPECT_EQ(d64_n64_htd_1xcc[1].q_tile, 14);
            EXPECT_EQ(d64_n64_htd_1xcc[1].head, 0);

            using Probe = GroupWgpL2KernelProbe<D64N64Kernel>;
            ck_tile::ScopedFmhaFwdTestTopologyOverride non_gfx125_guard{256u, 8u, false};
            auto [k0, g0] = fmha_fwd_create_kargs_and_grids<D64N64Kernel>(
                make_group_htd_args(64, 2, 16, 2, 2048, 4096));
            EXPECT_EQ(k0.group_num_xcds, 0u);
            const std::size_t total0 = static_cast<std::size_t>(g0.x) * g0.y * g0.z;
            ASSERT_LE(total0, kMaxProbeWgs);
            const typename Probe::Args pargs0{
                static_cast<ck_tile::FmhaFwdTileIndex*>(out_dev.GetDeviceBuffer()), k0};
            ck_tile::launch_kernel(
                ck_tile::stream_config{nullptr, false, 0},
                ck_tile::make_kernel<1, ck_tile::gfx125_t>(Probe{}, g0, dim3(32), 0, pargs0));
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            std::vector<ck_tile::FmhaFwdTileIndex> host_zero(total0);
            out_dev.FromDevice(host_zero.data(), total0 * sizeof(ck_tile::FmhaFwdTileIndex));
            expect_bijection(host_zero, 2, 16, 16);
            EXPECT_EQ(host_zero[0].q_tile, 15);
            EXPECT_EQ(host_zero[1].q_tile, 14);
            EXPECT_EQ(host_zero[1].head, 0);
        }

        // Mixed Q/O permutations (-iperm != -operm) on 8-XCC D64:
        // - Q=HTD, O=THD (-iperm=1 -operm=0) with HKV=4 bypasses Path::HeadMajor (q_tile=15) while
        //   suppressing kv_head swizzle (head=l) because O heads are interleaved 128 B THD.
        // - Q=THD, O=HTD (-iperm=0 -operm=1) with HKV=2 activates kv_head swizzle because O heads
        //   are contiguous per head (>= 256 B head stride, no per-row head interleaving).
        // - Discriminate both conjuncts and sizeof(ODataType) scaling in o_heads_line_isolated:
        //   (a) stride_o=64, nhead_stride_o=64 (1-row HTD, 128 B < 256 B) -> suppressed;
        //   (b) stride_o=64, nhead_stride_o=128 (2-row HTD, 256 B >= 256 B) -> swizzled;
        //   (c) stride_o=16*128, nhead_stride_o=128 (padded THD, stride_o != hdim_v) -> suppressed.
        {
            auto q_htd_o_thd_args           = make_group_htd_args(64, 2, 16, 4, 2048, 4096);
            q_htd_o_thd_args.stride_o       = 16 * 64;
            q_htd_o_thd_args.nhead_stride_o = 64;
            const auto d64_qhtd_othd        = run_probe(D64N64Kernel{}, q_htd_o_thd_args, 256u, 8u);
            expect_bijection(d64_qhtd_othd, 2, 16, 16);
            for(int l = 0; l < 16; ++l)
            {
                EXPECT_EQ(d64_qhtd_othd[l].q_tile, 15);
                EXPECT_EQ(d64_qhtd_othd[l].head, l);
            }

            auto q_thd_o_htd_args           = make_group_args(64, 2, 16, 2, 2048, 4096);
            q_thd_o_htd_args.stride_o       = 64;
            q_thd_o_htd_args.nhead_stride_o = 2 * 2048 * 64;
            const auto d64_qthd_ohtd        = run_probe(D64N64Kernel{}, q_thd_o_htd_args, 256u, 8u);
            expect_bijection(d64_qthd_ohtd, 2, 16, 16);
            for(int l = 0; l < 16; ++l)
                EXPECT_EQ(d64_qthd_ohtd[l].head / 8, l % 2);

            auto o_1row_htd           = make_group_args(64, 2, 16, 2, 2048, 4096);
            o_1row_htd.stride_o       = 64;
            o_1row_htd.nhead_stride_o = 64; // 128 B < 256 B
            const auto p_1row         = run_probe(D64N64Kernel{}, o_1row_htd, 256u, 8u);
            for(int l = 0; l < 16; ++l)
                EXPECT_EQ(p_1row[l].head, l);

            auto o_2row_htd           = make_group_args(64, 2, 16, 2, 2048, 4096);
            o_2row_htd.stride_o       = 64;
            o_2row_htd.nhead_stride_o = 128; // 256 B >= 256 B (elements=128 < 256)
            const auto p_2row         = run_probe(D64N64Kernel{}, o_2row_htd, 256u, 8u);
            for(int l = 0; l < 16; ++l)
                EXPECT_EQ(p_2row[l].head / 8, l % 2);

            auto o_padded_thd           = make_group_args(64, 2, 16, 2, 2048, 4096);
            o_padded_thd.stride_o       = 16 * 128; // stride_o != hdim_v
            o_padded_thd.nhead_stride_o = 128;      // 256 B
            const auto p_padded_thd     = run_probe(D64N64Kernel{}, o_padded_thd, 256u, 8u);
            for(int l = 0; l < 16; ++l)
                EXPECT_EQ(p_padded_thd[l].head, l);
        }

        // B=32, H=8, Q=16 (4096 WGs, HTD): L=0..7 must all map to q_tile=15 across XCDs 0..7.
        {
            ck_tile::DeviceMem large_out_dev(4096 * sizeof(ck_tile::FmhaFwdTileIndex));
            auto run_large_probe = [&](fmha_fwd_args a, std::uint32_t cus, std::uint32_t xccs) {
                using Probe = GroupWgpL2KernelProbe<D128Kernel>;
                ck_tile::ScopedFmhaFwdTestTopologyOverride guard{cus, xccs};
                auto [kargs, grids]     = fmha_fwd_create_kargs_and_grids<D128Kernel>(a);
                const std::size_t total = static_cast<std::size_t>(grids.x) * grids.y * grids.z;
                EXPECT_LE(total, 4096u);
                if(total > 4096u)
                    return std::vector<ck_tile::FmhaFwdTileIndex>{};
                const typename Probe::Args pargs{
                    static_cast<ck_tile::FmhaFwdTileIndex*>(large_out_dev.GetDeviceBuffer()),
                    kargs};
                ck_tile::launch_kernel(
                    ck_tile::stream_config{nullptr, false, 0},
                    ck_tile::make_kernel<1, ck_tile::gfx125_t>(Probe{}, grids, dim3(32), 0, pargs));
                EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
                std::vector<ck_tile::FmhaFwdTileIndex> host_out(total);
                large_out_dev.FromDevice(host_out.data(),
                                         total * sizeof(ck_tile::FmhaFwdTileIndex));
                return host_out;
            };

            const auto htd_mha =
                run_large_probe(make_group_htd_args(128, 32, 8, 8, 2048, 32 * 2048), 256u, 8u);
            expect_bijection(htd_mha, 32, 8, 16);
            for(int l = 0; l < 8; ++l)
            {
                EXPECT_EQ(htd_mha[l].q_tile, 15);
                EXPECT_EQ(htd_mha[l].head, l);
                EXPECT_EQ(htd_mha[l].batch, 0);
            }

            // B=2, H=32/8, Q=32 (2048 WGs, HTD): XCD x owns kv_head == x exclusively.
            const auto htd_gqa =
                run_large_probe(make_group_htd_args(128, 2, 32, 8, 4096, 2 * 4096), 256u, 8u);
            expect_bijection(htd_gqa, 2, 32, 32);
            for(int l = 0; l < 32; ++l)
            {
                EXPECT_EQ(htd_gqa[l].q_tile, 31);
                EXPECT_EQ(htd_gqa[l].head / 4, l % 8);
            }

            // Same 2048-WG HTD GQA launch on 96-CU / 3-XCC: bypasses Path::HeadMajor (q_tile=31)
            // while disabling kv_head swizzle so plain Path::Grid head ordering is preserved.
            const auto htd_gqa_96 =
                run_large_probe(make_group_htd_args(128, 2, 32, 8, 4096, 2 * 4096), 96u, 3u);
            expect_bijection(htd_gqa_96, 2, 32, 32);
            for(int l = 0; l < 32; ++l)
            {
                EXPECT_EQ(htd_gqa_96[l].q_tile, 31);
                EXPECT_EQ(htd_gqa_96[l].head, l);
            }
        }

        // 6. Unmasked narrow-head D64 group-mode qr_tdm_sched GetTileIndex on GPU: THD GQA with
        //    HKV=8 >= 8 swizzles kv_head so adjacent 128 B output heads stay on the same XCD,
        //    while HKV=4 < 8 keeps plain Path::Grid and HTD retains Path::HeadMajor.
        {
            using UnmaskedD64Prob =
                typename ck_tile::test::Model<64, true, false, false, Data, 128, 64, 128>::Problem;
            using UnmaskedD64Kernel =
                ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<UnmaskedD64Prob>,
                                       Epilogue>;
            auto thd_unmasked_gqa              = make_group_args(64, 1, 32, 8, 2048, 2048);
            thd_unmasked_gqa.mask_type         = 0;
            thd_unmasked_gqa.window_size_left  = -1;
            thd_unmasked_gqa.window_size_right = -1;
            const auto p_thd_gqa = run_probe(UnmaskedD64Kernel{}, thd_unmasked_gqa, 256u, 8u);
            expect_bijection(p_thd_gqa, 1, 32, 16);
            for(int l = 0; l < 32; ++l)
                EXPECT_EQ(p_thd_gqa[l].head / 4, l % 8);

            auto thd_unmasked_kv4              = make_group_args(64, 2, 16, 4, 2048, 4096);
            thd_unmasked_kv4.mask_type         = 0;
            thd_unmasked_kv4.window_size_left  = -1;
            thd_unmasked_kv4.window_size_right = -1;
            const auto p_thd_kv4 = run_probe(UnmaskedD64Kernel{}, thd_unmasked_kv4, 256u, 8u);
            expect_bijection(p_thd_kv4, 2, 16, 16);
            for(int l = 0; l < 16; ++l)
                EXPECT_EQ(p_thd_kv4[l].head, l);

            auto htd_unmasked_gqa              = make_group_htd_args(64, 1, 32, 8, 2048, 2048);
            htd_unmasked_gqa.mask_type         = 0;
            htd_unmasked_gqa.window_size_left  = -1;
            htd_unmasked_gqa.window_size_right = -1;
            const auto p_htd_gqa = run_probe(UnmaskedD64Kernel{}, htd_unmasked_gqa, 256u, 8u);
            expect_bijection(p_htd_gqa, 1, 32, 16);
            EXPECT_EQ(p_htd_gqa[0].q_tile, 0);
            EXPECT_EQ(p_htd_gqa[1].q_tile, 1);
            EXPECT_EQ(p_htd_gqa[1].head, 0);
        }

        // 7. Batch-mode 512-WG GroupWgpL2 GetTileIndex on GPU:
        //    - B=1, H=8, S=8192 (T=64 -> 512 WGs) pairs Slot 0 (L) and Slot 1 (L+256) onto
        //      complementary Q tiles (q[L] + q[L+256] == 63) on the same head at 256 CU / 8 XCC,
        //      falling back to monotonic XcdCausal / BatchCausal at 96 CU / 3 XCC, finite SWA,
        //      non-square K, or cu_seqlen_q_ptr varlen.
        //    - B=2, H=32/8, S=1024 (T=8 -> 512 WGs) pairs q[L] + q[L+256] == 7 and pins GQA
        //      query heads to their 4-XCC L2 domain.
        //    - D64 M128xN128 (OHeadBytes = 128 < 256 B) takes GroupWgpL2 on BHSD (head-isolated O)
        //      and suppresses it on BSHD (interleaved 128 B output heads).
        {
            using BatchD128Prob = typename ck_tile::test::
                Model<128, false, true, false, Data, 128, 128, 128>::Problem;
            using BatchD128Kernel =
                ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<BatchD128Prob>,
                                       Epilogue>;
            using BatchD64Prob =
                typename ck_tile::test::Model<64, false, true, false, Data, 128, 64, 128>::Problem;
            using BatchD64Kernel =
                ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<BatchD64Prob>,
                                       Epilogue>;

            auto make_batch_args =
                [&](int dim, int b, int h, int hkv, int sq, int sk, bool bhsd = true) {
                    fmha_fwd_args a{};
                    const int dv   = dim == 192 ? 128 : dim;
                    a.batch        = b;
                    a.nhead_q      = h;
                    a.nhead_k      = hkv;
                    a.hdim_q       = dim;
                    a.hdim_v       = dv;
                    a.seqlen_q     = sq;
                    a.seqlen_k     = sk;
                    a.max_seqlen_q = sq;
                    if(bhsd)
                    {
                        a.stride_q       = dim;
                        a.stride_k       = dim;
                        a.stride_v       = dv;
                        a.stride_o       = dv;
                        a.nhead_stride_q = sq * dim;
                        a.nhead_stride_k = sk * dim;
                        a.nhead_stride_v = sk * dv;
                        a.nhead_stride_o = sq * dv;
                    }
                    else
                    {
                        a.stride_q       = h * dim;
                        a.stride_k       = hkv * dim;
                        a.stride_v       = hkv * dv;
                        a.stride_o       = h * dv;
                        a.nhead_stride_q = dim;
                        a.nhead_stride_k = dim;
                        a.nhead_stride_v = dv;
                        a.nhead_stride_o = dv;
                    }
                    a.batch_stride_q    = h * sq * dim;
                    a.batch_stride_k    = hkv * sk * dim;
                    a.batch_stride_v    = hkv * sk * dv;
                    a.batch_stride_o    = h * sq * dv;
                    a.mask_type         = static_cast<int>(mask_enum::mask_bottom_right);
                    a.window_size_left  = -1;
                    a.window_size_right = 0;
                    return a;
                };

            const auto b_8k_256 =
                run_probe(BatchD128Kernel{}, make_batch_args(128, 1, 8, 8, 8192, 8192), 256u, 8u);
            expect_bijection(b_8k_256, 1, 8, 64);
            for(int l : {0, 7, 64, 248, 255})
            {
                EXPECT_EQ(b_8k_256[l].batch, 0);
                EXPECT_EQ(b_8k_256[l + 256].batch, 0);
                EXPECT_EQ(b_8k_256[l].head, b_8k_256[l + 256].head);
                EXPECT_EQ(b_8k_256[l].q_tile + b_8k_256[l + 256].q_tile, 63);
            }

            // 96-CU / 3-XCC disables enable_256cu_wgp_l2 and retains monotonic causal order
            // (L=0 -> q=63, L=256 -> q=31 -> sum 94 != 63).
            const auto b_8k_96 =
                run_probe(BatchD128Kernel{}, make_batch_args(128, 1, 8, 8, 8192, 8192), 96u, 3u);
            expect_bijection(b_8k_96, 1, 8, 64);
            EXPECT_EQ(b_8k_96[0].q_tile, 63);
            EXPECT_EQ(b_8k_96[256].q_tile, 31);

            // Finite SWA (window_size_left = 2048 >= 0) retains monotonic order.
            auto b_8k_swa             = make_batch_args(128, 1, 8, 8, 8192, 8192);
            b_8k_swa.window_size_left = 2048;
            const auto mapped_b_swa   = run_probe(BatchD128Kernel{}, b_8k_swa, 256u, 8u);
            expect_bijection(mapped_b_swa, 1, 8, 64);
            EXPECT_EQ(mapped_b_swa[0].q_tile, 63);
            EXPECT_EQ(mapped_b_swa[256].q_tile, 31);

            // Non-square (seqlen_q = 8192 != seqlen_k = 8320) retains fallback order.
            const auto mapped_b_nonsq =
                run_probe(BatchD128Kernel{}, make_batch_args(128, 1, 8, 8, 8192, 8320), 256u, 8u);
            expect_bijection(mapped_b_nonsq, 1, 8, 64);
            EXPECT_EQ(mapped_b_nonsq[0].q_tile, 63);
            EXPECT_EQ(mapped_b_nonsq[256].q_tile, 31);

            // Varlen batch (cu_seqlen_q_ptr != nullptr) retains fallback order.
            auto b_8k_varlen            = make_batch_args(128, 1, 8, 8, 8192, 8192);
            b_8k_varlen.cu_seqlen_q_ptr = out_dev.GetDeviceBuffer();
            const auto mapped_b_varlen  = run_probe(BatchD128Kernel{}, b_8k_varlen, 256u, 8u);
            expect_bijection(mapped_b_varlen, 1, 8, 64);
            EXPECT_EQ(mapped_b_varlen[0].q_tile, 63);
            EXPECT_EQ(mapped_b_varlen[256].q_tile, 31);

            // GQA 512-WG (B=2, H=32/8, S=1024, T=8 -> 512 WGs): complementary q_tile sum == 7.
            const auto b_gqa_256 =
                run_probe(BatchD128Kernel{}, make_batch_args(128, 2, 32, 8, 1024, 1024), 256u, 8u);
            expect_bijection(b_gqa_256, 2, 32, 8);
            for(int l : {0, 7, 64, 255})
            {
                EXPECT_EQ(b_gqa_256[l].batch, b_gqa_256[l + 256].batch);
                EXPECT_EQ(b_gqa_256[l].head, b_gqa_256[l + 256].head);
                EXPECT_EQ(b_gqa_256[l].q_tile + b_gqa_256[l + 256].q_tile, 7);
            }

            // Narrow-head D64 M128xN128: BHSD (bhsd=true) takes GroupWgpL2 (q[0]+q[256] == 63),
            // while BSHD (bhsd=false, 128 B interleaved O heads) suppresses GroupWgpL2.
            const auto b_d64_bhsd = run_probe(
                BatchD64Kernel{}, make_batch_args(64, 1, 8, 8, 8192, 8192, true), 256u, 8u);
            expect_bijection(b_d64_bhsd, 1, 8, 64);
            EXPECT_EQ(b_d64_bhsd[0].q_tile + b_d64_bhsd[256].q_tile, 63);

            const auto b_d64_bshd = run_probe(
                BatchD64Kernel{}, make_batch_args(64, 1, 8, 8, 8192, 8192, false), 256u, 8u);
            expect_bijection(b_d64_bshd, 1, 8, 64);
            EXPECT_NE(b_d64_bshd[0].q_tile + b_d64_bshd[256].q_tile, 63);
        }
    }
}

TEST_F(QrTdmSchedWgpL2AndDualQ, GroupHtdGqaFallbackSampledReference)
{
    // End-to-end sampled-row FP32-reference verification (plus full-output finiteness and stray-O
    // guard) of group-mode masked HTD (is_bhsd=true) + GQA fallback outside GroupWgpL2
    // (2*16*8 = 256 WGs) under both 256-CU/8-XCC (swizzled Path::Grid) and 96-CU/3-XCC (plain
    // Path::Grid), covering both nlse and lse.
    constexpr int kDim    = 128;
    constexpr int kHeadsQ = 16;
    constexpr int kHeadsK = 2;
    const std::vector<int32_t> q_lengths{1024, 900};
    const std::vector<int32_t> k_lengths{1024, 1024};
    const int batch           = static_cast<int>(q_lengths.size());
    const auto q_starts       = Starts(q_lengths);
    const auto k_starts       = Starts(k_lengths);
    const int physical_q_rows = q_starts.back();
    const int physical_k_rows = k_starts.back();

    const Layout q_layout(batch, kHeadsQ, physical_q_rows, kDim, true, true);
    const Layout k_layout(batch, kHeadsK, physical_k_rows, kDim, true, true);
    const Layout v_layout(batch, kHeadsK, physical_k_rows, kDim, true, true);
    const Layout o_layout(batch, kHeadsQ, physical_q_rows + 128, kDim, true, true);
    const Layout lse_layout(batch, kHeadsQ, physical_q_rows, 1, true, true);

    const auto q       = MakeInput(q_layout, q_lengths, q_starts, kHeadsQ, kDim, true, 10);
    const auto k       = MakeInput(k_layout, k_lengths, k_starts, kHeadsK, kDim, true, 11);
    const auto v       = MakeInput(v_layout, k_lengths, k_starts, kHeadsK, kDim, true, 12);
    const auto q_float = Decode(q);
    const auto k_float = Decode(k);
    const auto v_float = Decode(v);
    const float nan    = std::numeric_limits<float>::quiet_NaN();

    std::vector<reference::Sequence> reference_sequences;
    for(int seq = 0; seq < batch; ++seq)
    {
        reference::Sequence input;
        input.q = q_layout.View(q_float, q_layout.SequenceOffset(seq, q_starts[seq], true));
        input.k = k_layout.View(k_float, k_layout.SequenceOffset(seq, k_starts[seq], true));
        input.v = v_layout.View(v_float, v_layout.SequenceOffset(seq, k_starts[seq], true));
        input.query_length    = q_lengths[seq];
        input.key_length      = k_lengths[seq];
        input.query_heads     = kHeadsQ;
        input.kv_heads        = kHeadsK;
        input.query_dimension = kDim;
        input.value_dimension = kDim;
        input.score_scale     = 0.125f;
        const int alignment   = k_lengths[seq] - q_lengths[seq];
        input.is_masked       = [alignment](std::size_t query, std::size_t key) {
            return static_cast<int64_t>(key) > static_cast<int64_t>(query) + alignment;
        };
        for(int row = 0; row < q_lengths[seq]; row += 128)
            for(int off : {0, 16, 32, 48, 64, 80, 96, 112, 127})
                if(row + off < q_lengths[seq])
                    input.sampled_query_rows.push_back(static_cast<std::size_t>(row + off));
        input.sampled_query_rows.push_back(static_cast<std::size_t>(q_lengths[seq] - 1));
        std::sort(input.sampled_query_rows.begin(), input.sampled_query_rows.end());
        input.sampled_query_rows.erase(
            std::unique(input.sampled_query_rows.begin(), input.sampled_query_rows.end()),
            input.sampled_query_rows.end());
        reference_sequences.push_back(std::move(input));
    }
    const auto expected = reference::Compute(reference_sequences);

    std::vector<bool> logical_o(o_layout.elements, false);
    for(int seq = 0; seq < batch; ++seq)
    {
        const auto offset = o_layout.SequenceOffset(seq, q_starts[seq], true);
        for(int head = 0; head < kHeadsQ; ++head)
            for(int row = 0; row < q_lengths[seq]; ++row)
                for(int dim = 0; dim < kDim; ++dim)
                    logical_o[offset + head * o_layout.head_stride + row * o_layout.row_stride +
                              dim] = true;
    }

    ck_tile::DeviceMem q_dev(q.size() * sizeof(Data)), k_dev(k.size() * sizeof(Data)),
        v_dev(v.size() * sizeof(Data)), o_dev(o_layout.elements * sizeof(Data)),
        lse_dev(lse_layout.elements * sizeof(float)),
        q_starts_dev(q_starts.size() * sizeof(int32_t)),
        k_starts_dev(k_starts.size() * sizeof(int32_t)),
        k_lengths_dev(k_lengths.size() * sizeof(int32_t));
    q_dev.ToDevice(q.data());
    k_dev.ToDevice(k.data());
    v_dev.ToDevice(v.data());
    q_starts_dev.ToDevice(q_starts.data());
    k_starts_dev.ToDevice(k_starts.data());
    k_lengths_dev.ToDevice(k_lengths.data());

    using Epilogue =
        ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;
    using D128Prob =
        typename ck_tile::test::Model<128, true, true, false, Data, 128, 128, 128>::Problem;
    using D128Kernel =
        ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdmSched<D128Prob>, Epilogue>;

    for(bool lse : {false, true})
    {
        for(auto [cus, xccs, expect_swizzle] :
            std::array<std::tuple<std::uint32_t, std::uint32_t, bool>, 2>{
                {{256u, 8u, true}, {96u, 3u, false}}})
        {
            SCOPED_TRACE(std::string{lse ? "lse_" : "nlse_"} + std::to_string(cus) + "cu");
            std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
            std::vector<float> lse_data(lse_layout.elements, nan);
            o_dev.ToDevice(o.data());
            lse_dev.ToDevice(lse_data.data());

            std::string selected_kernel;
            fmha_fwd_args args{};
            args.selected_kernel_name = &selected_kernel;
            args.q_ptr                = q_dev.GetDeviceBuffer();
            args.k_ptr                = k_dev.GetDeviceBuffer();
            args.v_ptr                = v_dev.GetDeviceBuffer();
            args.o_ptr                = o_dev.GetDeviceBuffer();
            args.lse_ptr              = lse ? lse_dev.GetDeviceBuffer() : nullptr;
            args.seqstart_q_ptr       = q_starts_dev.GetDeviceBuffer();
            args.seqstart_k_ptr       = k_starts_dev.GetDeviceBuffer();
            // Provide per-sequence K lengths so D128 routes to C++ b128x128_o1_qr_tdm_sched_
            // rather than b128x128_o2_hc4 ASM (both C++ qr_tdm_sched and unclustered hc1 ASM
            // support kSupportsGroupKvHeadSwizzle; this check targets the C++ path).
            args.seqlen_k_ptr      = k_lengths_dev.GetDeviceBuffer();
            args.batch             = batch;
            args.nhead_q           = kHeadsQ;
            args.nhead_k           = kHeadsK;
            args.hdim_q            = kDim;
            args.hdim_v            = kDim;
            args.seqlen_q          = physical_q_rows;
            args.seqlen_k          = physical_k_rows;
            args.max_seqlen_q      = 1024;
            args.scale_s           = 0.125f;
            args.stride_q          = q_layout.row_stride;
            args.stride_k          = k_layout.row_stride;
            args.stride_v          = v_layout.row_stride;
            args.stride_o          = o_layout.row_stride;
            args.nhead_stride_q    = q_layout.head_stride;
            args.nhead_stride_k    = k_layout.head_stride;
            args.nhead_stride_v    = v_layout.head_stride;
            args.nhead_stride_o    = o_layout.head_stride;
            args.nhead_stride_lse  = lse_layout.head_stride;
            args.mask_type         = static_cast<int>(mask_enum::mask_bottom_right);
            args.window_size_left  = -1;
            args.window_size_right = 0;

            fmha_fwd_traits traits{};
            traits.hdim_q        = kDim;
            traits.hdim_v        = kDim;
            traits.data_type     = kDataType;
            traits.is_group_mode = true;
            traits.is_v_rowmajor = true;
            traits.mask_type     = mask_enum::mask_bottom_right;
            traits.bias_type     = bias_enum::no_bias;
            traits.has_lse       = lse;
            traits.qscale_type   = quant_scale_enum::no_scale;

            ck_tile::ScopedFmhaFwdTestTopologyOverride guard{cus, xccs};
            auto [kargs_probe, grids_probe] = fmha_fwd_create_kargs_and_grids<D128Kernel>(args);
            EXPECT_EQ(kargs_probe.group_num_xcds, static_cast<std::uint8_t>(xccs));
            EXPECT_EQ((kargs_probe.group_num_xcds > 1u) &&
                          ck_tile::FmhaFwdIsPow2U32(kargs_probe.group_num_xcds),
                      expect_swizzle);
            EXPECT_EQ(args.stride_q, kDim);
            EXPECT_GT(args.nhead_stride_q, kDim);

            const float elapsed =
                fmha_fwd(traits, args, ck_tile::stream_config{nullptr, false, 1, 0, 1});
            ASSERT_GE(elapsed, 0.0f);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_NE(selected_kernel.find("_o1_qr_tdm_sched_"), std::string::npos)
                << selected_kernel;
            EXPECT_EQ(selected_kernel.find("_hc4"), std::string::npos) << selected_kernel;
            EXPECT_NE(selected_kernel.find("b128x128"), std::string::npos) << selected_kernel;

            o_dev.FromDevice(o.data());
            if(lse)
                lse_dev.FromDevice(lse_data.data());
            const auto o_float = Decode(o);
            std::vector<reference::Output> outputs;
            for(int seq = 0; seq < batch; ++seq)
            {
                reference::Output out{
                    o_layout.View(o_float, o_layout.SequenceOffset(seq, q_starts[seq], true)),
                    std::nullopt};
                if(lse)
                    out.lse = lse_layout.View(lse_data,
                                              lse_layout.SequenceOffset(seq, q_starts[seq], true));
                outputs.push_back(out);
            }
            const std::size_t key_tile = ParseSelectedKeyTileSize(selected_kernel);
            ASSERT_GT(key_tile, 0u) << selected_kernel;
            const reference::AccuracyContract contract{
                std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, key_tile};
            const auto metrics =
                reference::Compare(reference_sequences, expected, outputs, {}, contract);
            EXPECT_TRUE(metrics.passed);
            std::size_t expected_checked_rows = 0;
            for(const auto& seq_ref : reference_sequences)
                expected_checked_rows +=
                    seq_ref.sampled_query_rows.size() * static_cast<std::size_t>(kHeadsQ);
            EXPECT_EQ(metrics.checked_rows, expected_checked_rows);
            EXPECT_EQ(metrics.scanned_output_elements,
                      static_cast<std::size_t>(physical_q_rows) *
                          static_cast<std::size_t>(kHeadsQ) * static_cast<std::size_t>(kDim));
            std::size_t stray_o = 0;
            for(std::size_t i = 0; i < o_float.size(); ++i)
                if(!logical_o[i] && !std::isnan(o_float[i]))
                    ++stray_o;
            EXPECT_EQ(stray_o, 0u);
        }
    }
}

TEST_F(QrTdmSchedWgpL2AndDualQ, D128M128N256AsmDenseDispatchAndRingLoops)
{
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipGetDeviceProperties(&properties, 0), hipSuccess);
    if(std::string_view{properties.gcnArchName}.compare(0, 7, "gfx1250") != 0)
        GTEST_SKIP() << "gfx1250 device required";

    constexpr int kDim    = 128;
    constexpr int kHeadsQ = 4;
    constexpr int kHeadsK = 2;
    const ck_tile::stream_config stream{nullptr, false, 1, 0, 1};

    // 1. Batch-mode generated dispatch above 16384 K crossover into b128x256 ASM
    //    with partial Q (Sq=300 -> 2 full M128 tiles + partial 3rd tile) and uneven K=16513
    //    (N = ceil(16513/256) = 65 tiles, exercising 2x unrolled steady loop + partial tail).
    for(bool bhsd : {false, true})
    {
        for(bool lse : {false, true})
        {
            const std::vector<int32_t> q_lens{300};
            const std::vector<int32_t> k_lens{16513};
            const std::vector<int32_t> q_starts{0, 300};
            const std::vector<int32_t> k_starts{0, 16513};
            const Layout q_layout(1, kHeadsQ, 300, kDim, bhsd, false);
            const Layout k_layout(1, kHeadsK, 16513, kDim, bhsd, false);
            const Layout v_layout(1, kHeadsK, 16513, kDim, bhsd, false);
            const Layout o_layout(1, kHeadsQ, 300, kDim, bhsd, false);
            const Layout lse_layout(1, kHeadsQ, 300, 1, true, false);
            const auto q       = MakeInput(q_layout, q_lens, q_starts, kHeadsQ, kDim, false, 0);
            const auto k       = MakeInput(k_layout, k_lens, k_starts, kHeadsK, kDim, false, 1);
            const auto v       = MakeInput(v_layout, k_lens, k_starts, kHeadsK, kDim, false, 2);
            const auto q_float = Decode(q);
            const auto k_float = Decode(k);
            const auto v_float = Decode(v);
            const float nan    = std::numeric_limits<float>::quiet_NaN();
            std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
            std::vector<float> lse_data(lse_layout.elements, nan);
            ck_tile::DeviceMem q_dev(q.size() * sizeof(Data)), k_dev(k.size() * sizeof(Data)),
                v_dev(v.size() * sizeof(Data)), o_dev(o.size() * sizeof(Data)),
                lse_dev(lse_data.size() * sizeof(float));
            q_dev.ToDevice(q.data());
            k_dev.ToDevice(k.data());
            v_dev.ToDevice(v.data());
            o_dev.ToDevice(o.data());
            lse_dev.ToDevice(lse_data.data());

            fmha_fwd_args args{};
            std::string selected_kernel;
            args.selected_kernel_name = &selected_kernel;
            args.q_ptr                = q_dev.GetDeviceBuffer();
            args.k_ptr                = k_dev.GetDeviceBuffer();
            args.v_ptr                = v_dev.GetDeviceBuffer();
            args.o_ptr                = o_dev.GetDeviceBuffer();
            args.lse_ptr              = lse ? lse_dev.GetDeviceBuffer() : nullptr;
            args.batch                = 1;
            args.nhead_q              = kHeadsQ;
            args.nhead_k              = kHeadsK;
            args.hdim_q               = kDim;
            args.hdim_v               = kDim;
            args.seqlen_q             = 300;
            args.seqlen_k             = 16513;
            args.max_seqlen_q         = 300;
            args.scale_s              = 0.0883883476f;
            args.stride_q             = q_layout.row_stride;
            args.stride_k             = k_layout.row_stride;
            args.stride_v             = v_layout.row_stride;
            args.stride_o             = o_layout.row_stride;
            args.nhead_stride_q       = q_layout.head_stride;
            args.nhead_stride_k       = k_layout.head_stride;
            args.nhead_stride_v       = v_layout.head_stride;
            args.nhead_stride_o       = o_layout.head_stride;
            args.nhead_stride_lse     = lse_layout.head_stride;
            args.batch_stride_q       = q_layout.batch_stride;
            args.batch_stride_k       = k_layout.batch_stride;
            args.batch_stride_v       = v_layout.batch_stride;
            args.batch_stride_o       = o_layout.batch_stride;
            args.batch_stride_lse     = lse_layout.batch_stride;
            args.window_size_left     = -1;
            args.window_size_right    = -1;

            fmha_fwd_traits traits{};
            traits.hdim_q        = kDim;
            traits.hdim_v        = kDim;
            traits.data_type     = kDataType;
            traits.is_group_mode = false;
            traits.is_v_rowmajor = true;
            traits.mask_type     = mask_enum::no_mask;
            traits.bias_type     = bias_enum::no_bias;
            traits.has_lse       = lse;
            traits.qscale_type   = quant_scale_enum::no_scale;

            ck_tile::ScopedFmhaFwdTestTopologyOverride guard_8cu{8u, 1u, true};
            ASSERT_GE(fmha_fwd(traits, args, stream), 0.0f);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_NE(selected_kernel.find("b128x256"), std::string::npos) << selected_kernel;
            EXPECT_NE(selected_kernel.find(ck_tile::get_max_cluster_size() >= 2
                                               ? "_o1_hc4_qr_tdm_asm_"
                                               : "_o1_qr_tdm_asm_"),
                      std::string::npos)
                << selected_kernel;

            o_dev.FromDevice(o.data());
            if(lse)
                lse_dev.FromDevice(lse_data.data());
            const auto o_float = Decode(o);
            reference::Sequence ref_seq;
            ref_seq.q               = q_layout.View(q_float, 0);
            ref_seq.k               = k_layout.View(k_float, 0);
            ref_seq.v               = v_layout.View(v_float, 0);
            ref_seq.query_length    = 300;
            ref_seq.key_length      = 16513;
            ref_seq.query_heads     = kHeadsQ;
            ref_seq.kv_heads        = kHeadsK;
            ref_seq.query_dimension = kDim;
            ref_seq.value_dimension = kDim;
            ref_seq.score_scale     = args.scale_s;
            // Sample across all 4 warps of M128 tiles 0, 1, and partial tile 2 (rows 256..299).
            ref_seq.sampled_query_rows = {
                0, 16, 32, 48, 63, 64, 80, 96, 112, 127, 128, 191, 192, 255, 256, 299};
            const std::vector<reference::Sequence> ref_seqs{ref_seq};
            const auto expected = reference::Compute(ref_seqs);
            reference::Output out{o_layout.View(o_float, 0), std::nullopt};
            if(lse)
                out.lse = lse_layout.View(lse_data, 0);
            const reference::AccuracyContract contract{
                std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, 128u};
            const auto metrics = reference::Compare(ref_seqs, expected, {out}, {}, contract);
            EXPECT_TRUE(metrics.passed) << "bhsd=" << bhsd << " lse=" << lse;
        }
    }

    // 2. Group-mode generated dispatch into b128x256 (kN=256) exercising N=0 (0), N=1 (64, 128,
    //    256), N=2 (384, 511), N=3 (639, 767), N=4 (895, 1024), and long uneven N=704 (180223)
    //    with all 11 sequences numerically verified against FP32 reference.
    for(bool lse : {false, true})
    {
        const std::vector<int32_t> q_lens{256, 256, 257, 256, 300, 256, 256, 256, 256, 256, 256};
        const std::vector<int32_t> k_lens{0, 64, 128, 256, 384, 511, 639, 767, 895, 1024, 180223};
        const int batch           = static_cast<int>(q_lens.size());
        const auto q_starts       = Starts(q_lens);
        const auto k_starts       = Starts(k_lens);
        const int physical_q_rows = q_starts.back();
        const int physical_k_rows = k_starts.back();
        const Layout q_layout(batch, kHeadsQ, physical_q_rows, kDim, false, true);
        const Layout k_layout(batch, kHeadsK, physical_k_rows, kDim, false, true);
        const Layout v_layout(batch, kHeadsK, physical_k_rows, kDim, false, true);
        const Layout o_layout(batch, kHeadsQ, physical_q_rows, kDim, false, true);
        const Layout lse_layout(batch, kHeadsQ, physical_q_rows, 1, true, true);
        const auto q       = MakeInput(q_layout, q_lens, q_starts, kHeadsQ, kDim, true, 0);
        const auto k       = MakeInput(k_layout, k_lens, k_starts, kHeadsK, kDim, true, 1);
        const auto v       = MakeInput(v_layout, k_lens, k_starts, kHeadsK, kDim, true, 2);
        const auto q_float = Decode(q);
        const auto k_float = Decode(k);
        const auto v_float = Decode(v);
        const float nan    = std::numeric_limits<float>::quiet_NaN();
        std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
        std::vector<float> lse_data(lse_layout.elements, nan);
        ck_tile::DeviceMem q_dev(q.size() * sizeof(Data)), k_dev(k.size() * sizeof(Data)),
            v_dev(v.size() * sizeof(Data)), o_dev(o.size() * sizeof(Data)),
            lse_dev(lse_data.size() * sizeof(float)), qs_dev(q_starts.size() * sizeof(int32_t)),
            ks_dev(k_starts.size() * sizeof(int32_t));
        q_dev.ToDevice(q.data());
        k_dev.ToDevice(k.data());
        v_dev.ToDevice(v.data());
        o_dev.ToDevice(o.data());
        lse_dev.ToDevice(lse_data.data());
        qs_dev.ToDevice(q_starts.data());
        ks_dev.ToDevice(k_starts.data());

        fmha_fwd_args args{};
        std::string selected_kernel;
        args.selected_kernel_name = &selected_kernel;
        args.q_ptr                = q_dev.GetDeviceBuffer();
        args.k_ptr                = k_dev.GetDeviceBuffer();
        args.v_ptr                = v_dev.GetDeviceBuffer();
        args.o_ptr                = o_dev.GetDeviceBuffer();
        args.lse_ptr              = lse ? lse_dev.GetDeviceBuffer() : nullptr;
        args.seqstart_q_ptr       = qs_dev.GetDeviceBuffer();
        args.seqstart_k_ptr       = ks_dev.GetDeviceBuffer();
        args.batch                = batch;
        args.nhead_q              = kHeadsQ;
        args.nhead_k              = kHeadsK;
        args.hdim_q               = kDim;
        args.hdim_v               = kDim;
        args.seqlen_q             = physical_q_rows;
        args.seqlen_k             = physical_k_rows;
        args.max_seqlen_q         = 300;
        args.scale_s              = 0.0883883476f;
        args.stride_q             = q_layout.row_stride;
        args.stride_k             = k_layout.row_stride;
        args.stride_v             = v_layout.row_stride;
        args.stride_o             = o_layout.row_stride;
        args.nhead_stride_q       = q_layout.head_stride;
        args.nhead_stride_k       = k_layout.head_stride;
        args.nhead_stride_v       = v_layout.head_stride;
        args.nhead_stride_o       = o_layout.head_stride;
        args.nhead_stride_lse     = lse_layout.head_stride;
        args.window_size_left     = -1;
        args.window_size_right    = -1;

        fmha_fwd_traits traits{};
        traits.hdim_q        = kDim;
        traits.hdim_v        = kDim;
        traits.data_type     = kDataType;
        traits.is_group_mode = true;
        traits.is_v_rowmajor = true;
        traits.mask_type     = mask_enum::no_mask;
        traits.bias_type     = bias_enum::no_bias;
        traits.has_lse       = lse;
        traits.qscale_type   = quant_scale_enum::no_scale;

        ck_tile::ScopedFmhaFwdTestTopologyOverride guard_16cu{16u, 1u, true};
        ASSERT_GE(fmha_fwd(traits, args, stream), 0.0f);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(selected_kernel.find("b128x256"), std::string::npos) << selected_kernel;
        EXPECT_NE(selected_kernel.find(ck_tile::get_max_cluster_size() >= 2 ? "_o1_hc4_qr_tdm_asm_"
                                                                            : "_o1_qr_tdm_asm_"),
                  std::string::npos)
            << selected_kernel;

        o_dev.FromDevice(o.data());
        if(lse)
            lse_dev.FromDevice(lse_data.data());
        const auto o_float = Decode(o);
        std::vector<reference::Sequence> ref_seqs;
        std::vector<reference::Output> outs;
        for(int seq = 0; seq < batch; ++seq)
        {
            reference::Sequence input;
            input.q = q_layout.View(q_float, q_layout.SequenceOffset(seq, q_starts[seq], true));
            input.k = k_layout.View(k_float, k_layout.SequenceOffset(seq, k_starts[seq], true));
            input.v = v_layout.View(v_float, v_layout.SequenceOffset(seq, k_starts[seq], true));
            input.query_length    = q_lens[seq];
            input.key_length      = k_lens[seq];
            input.query_heads     = kHeadsQ;
            input.kv_heads        = kHeadsK;
            input.query_dimension = kDim;
            input.value_dimension = kDim;
            input.score_scale     = args.scale_s;
            if(seq == batch - 1)
                input.sampled_query_rows = {
                    0, 16, 32, 48, 63, 64, 80, 96, 112, 127, 128, 191, 192, 255};
            ref_seqs.push_back(input);
            reference::Output out{
                o_layout.View(o_float, o_layout.SequenceOffset(seq, q_starts[seq], true)),
                std::nullopt};
            if(lse)
                out.lse =
                    lse_layout.View(lse_data, lse_layout.SequenceOffset(seq, q_starts[seq], true));
            outs.push_back(out);
        }
        const auto expected = reference::Compute(ref_seqs);
        const reference::AccuracyContract contract{
            std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, 128u};
        const auto metrics = reference::Compare(ref_seqs, expected, outs, {}, contract);
        EXPECT_TRUE(metrics.passed);
    }

    // 3. Unmasked G = T * R >= 256 stream-major wave-packing + partial-tail check on 256-CU
    //    override: B=1, Hq=16, Hkv=4 (R=4), Sq=16500 (M=128 -> T=129, G=516 >= 256, total=2064),
    //    uneven Sk=16767 (N = ceil(16767/256) = 66 tiles) across lse in {false, true}.
    for(bool lse : {false, true})
    {
        constexpr int kGqaQ = 16;
        constexpr int kGqaK = 4;
        const std::vector<int32_t> q_lens{16500};
        const std::vector<int32_t> k_lens{16767};
        const std::vector<int32_t> q_starts{0, 16500};
        const std::vector<int32_t> k_starts{0, 16767};
        const Layout q_layout(1, kGqaQ, 16500, kDim, false, false);
        const Layout k_layout(1, kGqaK, 16767, kDim, false, false);
        const Layout v_layout(1, kGqaK, 16767, kDim, false, false);
        const Layout o_layout(1, kGqaQ, 16500, kDim, false, false);
        const Layout lse_layout(1, kGqaQ, 16500, 1, true, false);
        const auto q       = MakeInput(q_layout, q_lens, q_starts, kGqaQ, kDim, false, 7);
        const auto k       = MakeInput(k_layout, k_lens, k_starts, kGqaK, kDim, false, 8);
        const auto v       = MakeInput(v_layout, k_lens, k_starts, kGqaK, kDim, false, 9);
        const auto q_float = Decode(q);
        const auto k_float = Decode(k);
        const auto v_float = Decode(v);
        const float nan    = std::numeric_limits<float>::quiet_NaN();
        std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
        std::vector<float> lse_data(lse_layout.elements, nan);
        ck_tile::DeviceMem q_dev(q.size() * sizeof(Data)), k_dev(k.size() * sizeof(Data)),
            v_dev(v.size() * sizeof(Data)), o_dev(o.size() * sizeof(Data)),
            lse_dev(lse_data.size() * sizeof(float));
        q_dev.ToDevice(q.data());
        k_dev.ToDevice(k.data());
        v_dev.ToDevice(v.data());
        o_dev.ToDevice(o.data());
        lse_dev.ToDevice(lse_data.data());

        fmha_fwd_args args{};
        std::string selected_kernel;
        args.selected_kernel_name = &selected_kernel;
        args.q_ptr                = q_dev.GetDeviceBuffer();
        args.k_ptr                = k_dev.GetDeviceBuffer();
        args.v_ptr                = v_dev.GetDeviceBuffer();
        args.o_ptr                = o_dev.GetDeviceBuffer();
        args.lse_ptr              = lse ? lse_dev.GetDeviceBuffer() : nullptr;
        args.batch                = 1;
        args.nhead_q              = kGqaQ;
        args.nhead_k              = kGqaK;
        args.hdim_q               = kDim;
        args.hdim_v               = kDim;
        args.seqlen_q             = 16500;
        args.seqlen_k             = 16767;
        args.max_seqlen_q         = 16500;
        args.scale_s              = 0.0883883476f;
        args.stride_q             = q_layout.row_stride;
        args.stride_k             = k_layout.row_stride;
        args.stride_v             = v_layout.row_stride;
        args.stride_o             = o_layout.row_stride;
        args.nhead_stride_q       = q_layout.head_stride;
        args.nhead_stride_k       = k_layout.head_stride;
        args.nhead_stride_v       = v_layout.head_stride;
        args.nhead_stride_o       = o_layout.head_stride;
        args.nhead_stride_lse     = lse_layout.head_stride;
        args.batch_stride_q       = q_layout.batch_stride;
        args.batch_stride_k       = k_layout.batch_stride;
        args.batch_stride_v       = v_layout.batch_stride;
        args.batch_stride_o       = o_layout.batch_stride;
        args.batch_stride_lse     = lse_layout.batch_stride;
        args.mask_type            = 0;
        args.window_size_left     = -1;
        args.window_size_right    = -1;

        fmha_fwd_traits traits{};
        traits.hdim_q        = kDim;
        traits.hdim_v        = kDim;
        traits.data_type     = kDataType;
        traits.is_group_mode = false;
        traits.is_v_rowmajor = true;
        traits.mask_type     = mask_enum::no_mask;
        traits.bias_type     = bias_enum::no_bias;
        traits.has_lse       = lse;
        traits.qscale_type   = quant_scale_enum::no_scale;

        ck_tile::ScopedFmhaFwdTestTopologyOverride guard_256cu{256u, 8u, true};
        ASSERT_GE(fmha_fwd(traits, args, stream), 0.0f);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(selected_kernel.find("b128x256"), std::string::npos) << selected_kernel;
        EXPECT_NE(selected_kernel.find(ck_tile::get_max_cluster_size() >= 2 ? "_o1_hc4_qr_tdm_asm_"
                                                                            : "_o1_qr_tdm_asm_"),
                  std::string::npos)
            << selected_kernel;
        EXPECT_NE(selected_kernel.find("_nmask_"), std::string::npos) << selected_kernel;

        o_dev.FromDevice(o.data());
        if(lse)
            lse_dev.FromDevice(lse_data.data());
        const auto o_float = Decode(o);
        reference::Sequence input;
        input.q               = q_layout.View(q_float, 0);
        input.k               = k_layout.View(k_float, 0);
        input.v               = v_layout.View(v_float, 0);
        input.query_length    = 16500;
        input.key_length      = 16767;
        input.query_heads     = kGqaQ;
        input.kv_heads        = kGqaK;
        input.query_dimension = kDim;
        input.value_dimension = kDim;
        input.score_scale     = args.scale_s;
        input.is_masked       = [](std::size_t, std::size_t) { return false; };
        // Sample across packed 256-WG waves and partial tail Q tiles (including wave boundaries
        // and final partial M128 tile rows 16384..16499).
        input.sampled_query_rows = {0,     48,    63,    64,    80,    127,   128,
                                    191,   192,   255,   256,   8192,  15616, 15871,
                                    15872, 16127, 16128, 16383, 16384, 16450, 16499};
        const std::vector<reference::Sequence> ref_seqs{std::move(input)};
        reference::Output out{o_layout.View(o_float, 0), std::nullopt};
        if(lse)
            out.lse = lse_layout.View(lse_data, 0);
        const std::vector<reference::Output> outs{out};
        const auto expected = reference::Compute(ref_seqs);
        const reference::AccuracyContract contract{
            std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, 128u};
        const auto metrics = reference::Compare(ref_seqs, expected, outs, {}, contract);
        EXPECT_TRUE(metrics.passed) << "lse=" << lse;
    }
}

TEST_F(QrTdmSchedWgpL2AndDualQ, D128M128N256AsmMaskedCausalAndSwaDispatch)
{
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipGetDeviceProperties(&properties, 0), hipSuccess);
    if(std::string_view{properties.gcnArchName}.compare(0, 7, "gfx1250") != 0)
        GTEST_SKIP() << "gfx1250 device required";

    constexpr int kDim    = 128;
    constexpr int kHeadsQ = 4;
    constexpr int kHeadsK = 2;
    const ck_tile::stream_config stream{nullptr, false, 1, 0, 1};

    // 1. Batch-mode generated dispatch at exact 32768 Q / 32769 uneven K crossover across both
    //    unrestricted Causal (window_left = -1) and wide SWA (window_left = 16384).
    for(bool lse : {false, true})
    {
        for(int win_left : {-1, 16384})
        {
            constexpr int kSq = 32768;
            constexpr int kSk = 32769;
            const std::vector<int32_t> q_lens{kSq};
            const std::vector<int32_t> k_lens{kSk};
            const std::vector<int32_t> q_starts{0, kSq};
            const std::vector<int32_t> k_starts{0, kSk};
            const Layout q_layout(1, kHeadsQ, kSq, kDim, false, false);
            const Layout k_layout(1, kHeadsK, kSk, kDim, false, false);
            const Layout v_layout(1, kHeadsK, kSk, kDim, false, false);
            const Layout o_layout(1, kHeadsQ, kSq, kDim, false, false);
            const Layout lse_layout(1, kHeadsQ, kSq, 1, true, false);
            const auto q       = MakeInput(q_layout, q_lens, q_starts, kHeadsQ, kDim, false, 0);
            const auto k       = MakeInput(k_layout, k_lens, k_starts, kHeadsK, kDim, false, 1);
            const auto v       = MakeInput(v_layout, k_lens, k_starts, kHeadsK, kDim, false, 2);
            const auto q_float = Decode(q);
            const auto k_float = Decode(k);
            const auto v_float = Decode(v);
            const float nan    = std::numeric_limits<float>::quiet_NaN();
            std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
            std::vector<float> lse_data(lse_layout.elements, nan);
            ck_tile::DeviceMem q_dev(q.size() * sizeof(Data)), k_dev(k.size() * sizeof(Data)),
                v_dev(v.size() * sizeof(Data)), o_dev(o.size() * sizeof(Data)),
                lse_dev(lse_data.size() * sizeof(float));
            q_dev.ToDevice(q.data());
            k_dev.ToDevice(k.data());
            v_dev.ToDevice(v.data());
            o_dev.ToDevice(o.data());
            lse_dev.ToDevice(lse_data.data());

            fmha_fwd_args args{};
            std::string selected_kernel;
            args.selected_kernel_name = &selected_kernel;
            args.q_ptr                = q_dev.GetDeviceBuffer();
            args.k_ptr                = k_dev.GetDeviceBuffer();
            args.v_ptr                = v_dev.GetDeviceBuffer();
            args.o_ptr                = o_dev.GetDeviceBuffer();
            args.lse_ptr              = lse ? lse_dev.GetDeviceBuffer() : nullptr;
            args.batch                = 1;
            args.nhead_q              = kHeadsQ;
            args.nhead_k              = kHeadsK;
            args.hdim_q               = kDim;
            args.hdim_v               = kDim;
            args.seqlen_q             = kSq;
            args.seqlen_k             = kSk;
            args.max_seqlen_q         = kSq;
            args.scale_s              = 0.0883883476f;
            args.stride_q             = q_layout.row_stride;
            args.stride_k             = k_layout.row_stride;
            args.stride_v             = v_layout.row_stride;
            args.stride_o             = o_layout.row_stride;
            args.nhead_stride_q       = q_layout.head_stride;
            args.nhead_stride_k       = k_layout.head_stride;
            args.nhead_stride_v       = v_layout.head_stride;
            args.nhead_stride_o       = o_layout.head_stride;
            args.nhead_stride_lse     = lse_layout.head_stride;
            args.batch_stride_q       = q_layout.batch_stride;
            args.batch_stride_k       = k_layout.batch_stride;
            args.batch_stride_v       = v_layout.batch_stride;
            args.batch_stride_o       = o_layout.batch_stride;
            args.batch_stride_lse     = lse_layout.batch_stride;
            args.mask_type            = static_cast<int>(mask_enum::mask_bottom_right);
            args.window_size_left     = win_left;
            args.window_size_right    = 0;

            fmha_fwd_traits traits{};
            traits.hdim_q        = kDim;
            traits.hdim_v        = kDim;
            traits.data_type     = kDataType;
            traits.is_group_mode = false;
            traits.is_v_rowmajor = true;
            traits.mask_type     = mask_enum::mask_bottom_right;
            traits.bias_type     = bias_enum::no_bias;
            traits.has_lse       = lse;
            traits.qscale_type   = quant_scale_enum::no_scale;

            ck_tile::ScopedFmhaFwdTestTopologyOverride guard_256cu{256u, 8u, true};
            ASSERT_GE(fmha_fwd(traits, args, stream), 0.0f);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_NE(selected_kernel.find("b128x256"), std::string::npos) << selected_kernel;
            EXPECT_NE(selected_kernel.find(ck_tile::get_max_cluster_size() >= 2
                                               ? "_o1_hc4_qr_tdm_asm_"
                                               : "_o1_qr_tdm_asm_"),
                      std::string::npos)
                << selected_kernel;
            EXPECT_NE(selected_kernel.find("_mask_"), std::string::npos) << selected_kernel;

            o_dev.FromDevice(o.data());
            if(lse)
                lse_dev.FromDevice(lse_data.data());
            const auto o_float = Decode(o);
            reference::Sequence ref_seq;
            ref_seq.q               = q_layout.View(q_float, 0);
            ref_seq.k               = k_layout.View(k_float, 0);
            ref_seq.v               = v_layout.View(v_float, 0);
            ref_seq.query_length    = kSq;
            ref_seq.key_length      = kSk;
            ref_seq.query_heads     = kHeadsQ;
            ref_seq.kv_heads        = kHeadsK;
            ref_seq.query_dimension = kDim;
            ref_seq.value_dimension = kDim;
            ref_seq.score_scale     = args.scale_s;
            const int alignment     = kSk - kSq;
            ref_seq.is_masked       = [alignment, win_left](std::size_t query, std::size_t key) {
                const auto center = static_cast<int64_t>(query) + alignment;
                const auto column = static_cast<int64_t>(key);
                return (win_left >= 0 && column < center - win_left) || column > center;
            };
            ref_seq.sampled_query_rows = {0,     17,    34,    63,    64,    85,    102,
                                          127,   128,   191,   192,   255,   256,   511,
                                          16383, 16384, 16447, 16448, 16512, 32512, 32575,
                                          32576, 32703, 32704, 32767};
            const std::vector<reference::Sequence> ref_seqs{ref_seq};
            const auto expected = reference::Compute(ref_seqs);
            reference::Output out{o_layout.View(o_float, 0), std::nullopt};
            if(lse)
                out.lse = lse_layout.View(lse_data, 0);
            const reference::AccuracyContract contract{
                std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, 128u};
            const auto metrics = reference::Compare(ref_seqs, expected, {out}, {}, contract);
            EXPECT_TRUE(metrics.passed) << "lse=" << lse << " win_left=" << win_left;
        }
    }

    // 1b. Batch-mode top-left causal (mask_type=1, alignment=0) at Q=K=32768 with LSE enabled.
    {
        constexpr int kSq = 32768;
        const std::vector<int32_t> lens{kSq}, starts{0, kSq};
        const Layout q_layout(1, kHeadsQ, kSq, kDim, false, false);
        const Layout kv_layout(1, kHeadsK, kSq, kDim, false, false);
        const Layout lse_layout(1, kHeadsQ, kSq, 1, true, false);
        const auto q    = MakeInput(q_layout, lens, starts, kHeadsQ, kDim, false, 0);
        const auto k    = MakeInput(kv_layout, lens, starts, kHeadsK, kDim, false, 1);
        const auto v    = MakeInput(kv_layout, lens, starts, kHeadsK, kDim, false, 2);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<Data> o(q_layout.elements, ck_tile::type_convert<Data>(nan));
        std::vector<float> lse_data(lse_layout.elements, nan);
        ck_tile::DeviceMem q_dev(q.size() * sizeof(Data)), k_dev(k.size() * sizeof(Data)),
            v_dev(v.size() * sizeof(Data)), o_dev(o.size() * sizeof(Data)),
            lse_dev(lse_data.size() * sizeof(float));
        q_dev.ToDevice(q.data());
        k_dev.ToDevice(k.data());
        v_dev.ToDevice(v.data());
        o_dev.ToDevice(o.data());
        lse_dev.ToDevice(lse_data.data());

        fmha_fwd_args args{};
        std::string selected_kernel;
        args.selected_kernel_name = &selected_kernel;
        args.q_ptr                = q_dev.GetDeviceBuffer();
        args.k_ptr                = k_dev.GetDeviceBuffer();
        args.v_ptr                = v_dev.GetDeviceBuffer();
        args.o_ptr                = o_dev.GetDeviceBuffer();
        args.lse_ptr              = lse_dev.GetDeviceBuffer();
        args.batch                = 1;
        args.nhead_q              = kHeadsQ;
        args.nhead_k              = kHeadsK;
        args.hdim_q = args.hdim_v = kDim;
        args.seqlen_q = args.seqlen_k = args.max_seqlen_q = kSq;
        args.scale_s                                      = 0.0883883476f;
        args.stride_q = args.stride_o = q_layout.row_stride;
        args.stride_k = args.stride_v = kv_layout.row_stride;
        args.nhead_stride_q = args.nhead_stride_o = q_layout.head_stride;
        args.nhead_stride_k = args.nhead_stride_v = kv_layout.head_stride;
        args.nhead_stride_lse                     = lse_layout.head_stride;
        args.batch_stride_q = args.batch_stride_o = q_layout.batch_stride;
        args.batch_stride_k = args.batch_stride_v = kv_layout.batch_stride;
        args.batch_stride_lse                     = lse_layout.batch_stride;
        args.mask_type                            = static_cast<int>(mask_enum::mask_top_left);
        args.window_size_left                     = -1;
        args.window_size_right                    = 0;

        fmha_fwd_traits traits{};
        traits.hdim_q        = kDim;
        traits.hdim_v        = kDim;
        traits.data_type     = kDataType;
        traits.is_group_mode = false;
        traits.is_v_rowmajor = true;
        traits.mask_type     = mask_enum::mask_top_left;
        traits.bias_type     = bias_enum::no_bias;
        traits.has_lse       = true;
        traits.qscale_type   = quant_scale_enum::no_scale;
        ck_tile::ScopedFmhaFwdTestTopologyOverride guard_8cu{8u, 1u, true};
        ASSERT_GE(fmha_fwd(traits, args, stream), 0.0f);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(selected_kernel.find("b128x256"), std::string::npos) << selected_kernel;
        EXPECT_NE(selected_kernel.find(ck_tile::get_max_cluster_size() >= 2 ? "_o1_hc4_qr_tdm_asm_"
                                                                            : "_o1_qr_tdm_asm_"),
                  std::string::npos)
            << selected_kernel;
        EXPECT_NE(selected_kernel.find("_mask_"), std::string::npos) << selected_kernel;

        o_dev.FromDevice(o.data());
        lse_dev.FromDevice(lse_data.data());
        const auto q_f = Decode(q), k_f = Decode(k), v_f = Decode(v), o_f = Decode(o);
        reference::Sequence ref_seq{};
        ref_seq.q                  = q_layout.View(q_f, 0);
        ref_seq.k                  = kv_layout.View(k_f, 0);
        ref_seq.v                  = kv_layout.View(v_f, 0);
        ref_seq.query_length       = kSq;
        ref_seq.key_length         = kSq;
        ref_seq.query_heads        = kHeadsQ;
        ref_seq.kv_heads           = kHeadsK;
        ref_seq.query_dimension    = kDim;
        ref_seq.value_dimension    = kDim;
        ref_seq.score_scale        = args.scale_s;
        ref_seq.is_masked          = [](std::size_t qr, std::size_t kc) { return kc > qr; };
        ref_seq.sampled_query_rows = {0,     1,     17,    34,    63,    64,   85,    102,
                                      127,   128,   191,   192,   255,   256,  16384, 16447,
                                      16448, 32575, 32576, 32703, 32704, 32767};
        reference::Output out{q_layout.View(o_f, 0), lse_layout.View(lse_data, 0)};
        const auto expected = reference::Compute({ref_seq});
        const reference::AccuracyContract contract{
            std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, 128u};
        const auto metrics = reference::Compare({ref_seq}, expected, {out}, {}, contract);
        EXPECT_TRUE(metrics.passed) << "top_left M256 maxabs=" << metrics.max_abs_error;
    }

    // 2. Group-mode generated dispatch into masked b128x256 exercising:
    //    - N=1 (256 x 128),
    //    - N=3 uneven non-square (511 x 639),
    //    - empty-tile early exit (M128 q_tiles 0..1 of 600 x 300 bottom-right causal ->
    //      num_total_loop<=0) and partial-tile empty-row NaN guard (M128 q_tile=2 rows 256..299
    //      where l[i]==0),
    //    - plus a long sequence (130000 x 130100) across both unrestricted causal (-1) and wide
    //      sliding-window attention (window_size_left = 16384).
    for(int win_left : {-1, 16384})
    {
        for(bool lse : {false, true})
        {
            const std::vector<int32_t> q_lens{256, 511, 600, 130000};
            const std::vector<int32_t> k_lens{128, 639, 300, 130100};
            const int batch           = static_cast<int>(q_lens.size());
            const auto q_starts       = Starts(q_lens);
            const auto k_starts       = Starts(k_lens);
            const int physical_q_rows = q_starts.back();
            const int physical_k_rows = k_starts.back();
            const Layout q_layout(batch, kHeadsQ, physical_q_rows, kDim, false, true);
            const Layout k_layout(batch, kHeadsK, physical_k_rows, kDim, false, true);
            const Layout v_layout(batch, kHeadsK, physical_k_rows, kDim, false, true);
            const Layout o_layout(batch, kHeadsQ, physical_q_rows, kDim, false, true);
            const Layout lse_layout(batch, kHeadsQ, physical_q_rows, 1, true, true);
            const auto q       = MakeInput(q_layout, q_lens, q_starts, kHeadsQ, kDim, true, 0);
            const auto k       = MakeInput(k_layout, k_lens, k_starts, kHeadsK, kDim, true, 1);
            const auto v       = MakeInput(v_layout, k_lens, k_starts, kHeadsK, kDim, true, 2);
            const auto q_float = Decode(q);
            const auto k_float = Decode(k);
            const auto v_float = Decode(v);
            const float nan    = std::numeric_limits<float>::quiet_NaN();
            std::vector<Data> o(o_layout.elements, ck_tile::type_convert<Data>(nan));
            std::vector<float> lse_data(lse_layout.elements, nan);
            ck_tile::DeviceMem q_dev(q.size() * sizeof(Data)), k_dev(k.size() * sizeof(Data)),
                v_dev(v.size() * sizeof(Data)), o_dev(o.size() * sizeof(Data)),
                lse_dev(lse_data.size() * sizeof(float)), qs_dev(q_starts.size() * sizeof(int32_t)),
                ks_dev(k_starts.size() * sizeof(int32_t));
            q_dev.ToDevice(q.data());
            k_dev.ToDevice(k.data());
            v_dev.ToDevice(v.data());
            o_dev.ToDevice(o.data());
            lse_dev.ToDevice(lse_data.data());
            qs_dev.ToDevice(q_starts.data());
            ks_dev.ToDevice(k_starts.data());

            fmha_fwd_args args{};
            std::string selected_kernel;
            args.selected_kernel_name = &selected_kernel;
            args.q_ptr                = q_dev.GetDeviceBuffer();
            args.k_ptr                = k_dev.GetDeviceBuffer();
            args.v_ptr                = v_dev.GetDeviceBuffer();
            args.o_ptr                = o_dev.GetDeviceBuffer();
            args.lse_ptr              = lse ? lse_dev.GetDeviceBuffer() : nullptr;
            args.seqstart_q_ptr       = qs_dev.GetDeviceBuffer();
            args.seqstart_k_ptr       = ks_dev.GetDeviceBuffer();
            args.batch                = batch;
            args.nhead_q              = kHeadsQ;
            args.nhead_k              = kHeadsK;
            args.hdim_q               = kDim;
            args.hdim_v               = kDim;
            args.seqlen_q             = physical_q_rows;
            args.seqlen_k             = physical_k_rows;
            args.max_seqlen_q         = 130000;
            args.scale_s              = 0.0883883476f;
            args.stride_q             = q_layout.row_stride;
            args.stride_k             = k_layout.row_stride;
            args.stride_v             = v_layout.row_stride;
            args.stride_o             = o_layout.row_stride;
            args.nhead_stride_q       = q_layout.head_stride;
            args.nhead_stride_k       = k_layout.head_stride;
            args.nhead_stride_v       = v_layout.head_stride;
            args.nhead_stride_o       = o_layout.head_stride;
            args.nhead_stride_lse     = lse_layout.head_stride;
            args.mask_type            = static_cast<int>(mask_enum::mask_bottom_right);
            args.window_size_left     = win_left;
            args.window_size_right    = 0;

            fmha_fwd_traits traits{};
            traits.hdim_q        = kDim;
            traits.hdim_v        = kDim;
            traits.data_type     = kDataType;
            traits.is_group_mode = true;
            traits.is_v_rowmajor = true;
            traits.mask_type     = mask_enum::mask_bottom_right;
            traits.bias_type     = bias_enum::no_bias;
            traits.has_lse       = lse;
            traits.qscale_type   = quant_scale_enum::no_scale;

            ck_tile::ScopedFmhaFwdTestTopologyOverride guard_256cu{256u, 8u, true};
            ASSERT_GE(fmha_fwd(traits, args, stream), 0.0f);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_NE(selected_kernel.find("b128x256"), std::string::npos) << selected_kernel;
            EXPECT_NE(selected_kernel.find(ck_tile::get_max_cluster_size() >= 2
                                               ? "_o1_hc4_qr_tdm_asm_"
                                               : "_o1_qr_tdm_asm_"),
                      std::string::npos)
                << selected_kernel;
            EXPECT_NE(selected_kernel.find("_mask_"), std::string::npos) << selected_kernel;

            o_dev.FromDevice(o.data());
            if(lse)
                lse_dev.FromDevice(lse_data.data());
            const auto o_float = Decode(o);
            std::vector<reference::Sequence> ref_seqs;
            std::vector<reference::Output> outs;
            for(int seq = 0; seq < batch; ++seq)
            {
                reference::Sequence input;
                input.q = q_layout.View(q_float, q_layout.SequenceOffset(seq, q_starts[seq], true));
                input.k = k_layout.View(k_float, k_layout.SequenceOffset(seq, k_starts[seq], true));
                input.v = v_layout.View(v_float, v_layout.SequenceOffset(seq, k_starts[seq], true));
                input.query_length    = q_lens[seq];
                input.key_length      = k_lens[seq];
                input.query_heads     = kHeadsQ;
                input.kv_heads        = kHeadsK;
                input.query_dimension = kDim;
                input.value_dimension = kDim;
                input.score_scale     = args.scale_s;
                const int alignment   = k_lens[seq] - q_lens[seq];
                input.is_masked       = [alignment, win_left](std::size_t query, std::size_t key) {
                    const auto center = static_cast<int64_t>(query) + alignment;
                    const auto col    = static_cast<int64_t>(key);
                    return (win_left >= 0 && col < center - win_left) || col > center;
                };
                if(seq == batch - 1)
                {
                    // Sample across all 4 warps on leading M128 tiles (rows 0..256), mid-sequence
                    // active-left-window tiles (rows 65536..65791), and partial tail rows
                    // (129744..129999).
                    input.sampled_query_rows = {
                        0,     63,     64,     127,    128,    191,    192,    255,   256,   65536,
                        65553, 65570,  65599,  65600,  65621,  65638,  65663,  65664, 65727, 65728,
                        65791, 129744, 129792, 129855, 129856, 129983, 129984, 129999};
                }
                ref_seqs.push_back(std::move(input));
                reference::Output out{
                    o_layout.View(o_float, o_layout.SequenceOffset(seq, q_starts[seq], true)),
                    std::nullopt};
                if(lse)
                    out.lse = lse_layout.View(lse_data,
                                              lse_layout.SequenceOffset(seq, q_starts[seq], true));
                outs.push_back(out);
            }
            const auto expected = reference::Compute(ref_seqs);
            const reference::AccuracyContract contract{
                std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, 128u};
            const auto metrics = reference::Compare(ref_seqs, expected, outs, {}, contract);
            EXPECT_TRUE(metrics.passed) << "lse=" << lse << " win_left=" << win_left;
        }
    }
}

TEST_F(QrTdmSchedWgpL2AndDualQ, PeerDeviceStreamTopologyResolution)
{
    int dev_count = 0;
    ASSERT_EQ(hipGetDeviceCount(&dev_count), hipSuccess);
    if(dev_count < 2)
        GTEST_SKIP() << "Multi-GPU peer-stream check requires >= 2 visible HIP devices (found "
                     << dev_count << ")";

    int orig_dev = 0;
    ASSERT_EQ(hipGetDevice(&orig_dev), hipSuccess);
    const int peer_dev = (orig_dev == 0) ? 1 : 0;
    struct ScopedDeviceAndStream
    {
        int restore_dev        = 0;
        int stream_dev         = 0;
        hipStream_t stream_ptr = nullptr;
        void* q_buf            = nullptr;
        void* k_buf            = nullptr;
        void* v_buf            = nullptr;
        void* o_buf            = nullptr;
        ~ScopedDeviceAndStream()
        {
            if(stream_ptr != nullptr || q_buf != nullptr || k_buf != nullptr || v_buf != nullptr ||
               o_buf != nullptr)
                (void)hipSetDevice(stream_dev);
            if(stream_ptr != nullptr)
                (void)hipStreamDestroy(stream_ptr);
            if(q_buf != nullptr)
                (void)hipFree(q_buf);
            if(k_buf != nullptr)
                (void)hipFree(k_buf);
            if(v_buf != nullptr)
                (void)hipFree(v_buf);
            if(o_buf != nullptr)
                (void)hipFree(o_buf);
            (void)hipSetDevice(restore_dev);
        }
    } guard{orig_dev, peer_dev};

    ASSERT_EQ(hipSetDevice(peer_dev), hipSuccess);
    const auto [peer_cus, peer_xccs] = ck_tile::get_num_cus_and_xccs();
    const std::string peer_arch      = ck_tile::get_device_name();
    ASSERT_EQ(hipStreamCreate(&guard.stream_ptr), hipSuccess);
    ASSERT_EQ(hipSetDevice(orig_dev), hipSuccess);

    EXPECT_EQ(ck_tile::detail::resolve_device_id(nullptr), orig_dev);
    EXPECT_EQ(ck_tile::detail::resolve_device_id(guard.stream_ptr), peer_dev);
    EXPECT_EQ(ck_tile::GetFmhaFwdCuXccTopology(guard.stream_ptr),
              std::make_pair(peer_cus, peer_xccs));
    EXPECT_EQ(ck_tile::get_device_name(guard.stream_ptr), peer_arch);
    EXPECT_EQ(hipGetLastError(), hipSuccess);

    if(peer_arch.find("gfx125") != std::string::npos)
    {
        // (GFX125_QR_TDM_PINGPONG_IDLE_GRID_ROWS rows or more: a grid of fewer query blocks
        // than CUs stays on qr_tdm_sched)
        constexpr int kDim = 128, kHeads = 2, kSeq = 1024;
        const std::vector<int32_t> lens{kSeq}, starts{0, kSeq};
        const Layout layout(1, kHeads, kSeq, kDim, false, false);
        const auto q       = MakeInput(layout, lens, starts, kHeads, kDim, false, 11);
        const auto k       = MakeInput(layout, lens, starts, kHeads, kDim, false, 12);
        const auto v       = MakeInput(layout, lens, starts, kHeads, kDim, false, 13);
        const auto q_float = Decode(q), k_float = Decode(k), v_float = Decode(v);
        const float nan         = std::numeric_limits<float>::quiet_NaN();
        const std::size_t bytes = layout.elements * sizeof(Data);

        ASSERT_EQ(hipSetDevice(peer_dev), hipSuccess);
        ASSERT_EQ(hipMalloc(&guard.q_buf, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&guard.k_buf, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&guard.v_buf, bytes), hipSuccess);
        ASSERT_EQ(hipMalloc(&guard.o_buf, bytes), hipSuccess);
        ASSERT_EQ(hipMemcpy(guard.q_buf, q.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(guard.k_buf, k.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(guard.v_buf, v.data(), bytes, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipSetDevice(orig_dev), hipSuccess);

        reference::Sequence ref_seq;
        ref_seq.q               = layout.View(q_float, 0);
        ref_seq.k               = layout.View(k_float, 0);
        ref_seq.v               = layout.View(v_float, 0);
        ref_seq.query_length    = kSeq;
        ref_seq.key_length      = kSeq;
        ref_seq.query_heads     = kHeads;
        ref_seq.kv_heads        = kHeads;
        ref_seq.query_dimension = kDim;
        ref_seq.value_dimension = kDim;
        ref_seq.score_scale     = 0.0883883476f;
        ref_seq.is_masked       = [](std::size_t, std::size_t) { return false; };
        const std::vector<reference::Sequence> ref_seqs{std::move(ref_seq)};
        const auto expected = reference::Compute(ref_seqs);
        const reference::AccuracyContract contract{
            std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? 10 : 7, 128u};

        fmha_fwd_traits traits{};
        traits.hdim_q        = kDim;
        traits.hdim_v        = kDim;
        traits.data_type     = kDataType;
        traits.is_group_mode = false;
        traits.is_v_rowmajor = true;
        traits.mask_type     = mask_enum::no_mask;
        traits.bias_type     = bias_enum::no_bias;
        traits.has_lse       = false;
        traits.qscale_type   = quant_scale_enum::no_scale;

        std::string selected_kernel;
        fmha_fwd_args args{};
        args.selected_kernel_name = &selected_kernel;
        args.q_ptr                = guard.q_buf;
        args.k_ptr                = guard.k_buf;
        args.v_ptr                = guard.v_buf;
        args.o_ptr                = guard.o_buf;
        args.batch                = 1;
        args.nhead_q              = kHeads;
        args.nhead_k              = kHeads;
        args.hdim_q               = kDim;
        args.hdim_v               = kDim;
        args.seqlen_q             = kSeq;
        args.seqlen_k             = kSeq;
        args.max_seqlen_q         = kSeq;
        args.scale_s              = 0.0883883476f;
        args.stride_q             = layout.row_stride;
        args.stride_k             = layout.row_stride;
        args.stride_v             = layout.row_stride;
        args.stride_o             = layout.row_stride;
        args.nhead_stride_q       = layout.head_stride;
        args.nhead_stride_k       = layout.head_stride;
        args.nhead_stride_v       = layout.head_stride;
        args.nhead_stride_o       = layout.head_stride;
        args.batch_stride_q       = layout.batch_stride;
        args.batch_stride_k       = layout.batch_stride;
        args.batch_stride_v       = layout.batch_stride;
        args.batch_stride_o       = layout.batch_stride;
        args.mask_type            = 0;
        args.window_size_left     = -1;
        args.window_size_right    = -1;

        for(bool timed : {false, true})
        {
            const std::vector<Data> nan_fill(layout.elements, ck_tile::type_convert<Data>(nan));
            ASSERT_EQ(hipSetDevice(peer_dev), hipSuccess);
            ASSERT_EQ(hipMemcpy(guard.o_buf, nan_fill.data(), bytes, hipMemcpyHostToDevice),
                      hipSuccess);
            ASSERT_EQ(hipSetDevice(orig_dev), hipSuccess);

            selected_kernel.clear();
            const ck_tile::stream_config sc =
                timed ? ck_tile::stream_config{guard.stream_ptr, true, 0, 1, 2, true}
                      : ck_tile::stream_config{guard.stream_ptr, false, 0, 0, 1};
            const float elapsed = fmha_fwd(traits, args, sc);
            EXPECT_GE(elapsed, 0.0f) << "timed=" << timed;
            int current_dev = -1;
            ASSERT_EQ(hipGetDevice(&current_dev), hipSuccess);
            EXPECT_EQ(current_dev, orig_dev) << "timed=" << timed;
            EXPECT_EQ(hipGetLastError(), hipSuccess) << "timed=" << timed;
            ASSERT_EQ(hipStreamSynchronize(guard.stream_ptr), hipSuccess);
            const bool peer_is_gfx1250 = peer_arch.compare(0, 7, "gfx1250") == 0;
            EXPECT_NE(
                selected_kernel.find(peer_is_gfx1250 ? "_o2_qr_tdm_asm_" : "_o1_qr_tdm_sched_"),
                std::string::npos)
                << selected_kernel;

            std::vector<Data> o_host(layout.elements, ck_tile::type_convert<Data>(nan));
            ASSERT_EQ(hipSetDevice(peer_dev), hipSuccess);
            ASSERT_EQ(hipMemcpy(o_host.data(), guard.o_buf, bytes, hipMemcpyDeviceToHost),
                      hipSuccess);
            ASSERT_EQ(hipSetDevice(orig_dev), hipSuccess);
            const auto o_float = Decode(o_host);
            const std::vector<reference::Output> outs{{layout.View(o_float, 0), std::nullopt}};
            const auto metrics = reference::Compare(ref_seqs, expected, outs, {}, contract);
            EXPECT_TRUE(metrics.passed) << "timed=" << timed << " maxabs=" << metrics.max_abs_error;
        }
    }
}

TEST_F(QrTdmSchedWgpL2AndDualQ, MaxClusterDowngradeR4R8MakeKargsAndIsSupportedArgument)
{
    // Regression test exercising real FmhaFwdKernel::MakeKargs + GridSize + IsSupportedArgument
    // when runtime max_cluster is 2 or 3 with GQA R=4 or R=8 (both batch and group mode, both
    // M128xN256 o1_hc4 and M128xN128 o2_hc4): MakeKargs must downgrade cluster_size to 2 so
    // IsSupportedArgument accepts instead of rejecting cluster_size=4 and returning -1.
    using Epilogue =
        ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;

    std::vector<Data> dummy_buf(256, ck_tile::type_convert<Data>(0.0f));
    std::vector<int32_t> q_starts{0, 2048};
    std::vector<int32_t> k_starts{0, 16384};
    ck_tile::DeviceMem buf_dev(dummy_buf.size() * sizeof(Data));
    ck_tile::DeviceMem qs_dev(q_starts.size() * sizeof(int32_t));
    ck_tile::DeviceMem ks_dev(k_starts.size() * sizeof(int32_t));

    auto check_kernel = [&](auto kernel_tag, bool group_mode, int max_cluster, int r_qk) {
        using Kernel = decltype(kernel_tag);
        ck_tile::ScopedFmhaFwdTestMaxClusterOverride mc_guard{max_cluster};
        ck_tile::ScopedFmhaFwdTestTopologyOverride topo_guard{256u, 8u, true};

        fmha_fwd_args args{};
        args.q_ptr             = buf_dev.GetDeviceBuffer();
        args.k_ptr             = buf_dev.GetDeviceBuffer();
        args.v_ptr             = buf_dev.GetDeviceBuffer();
        args.o_ptr             = buf_dev.GetDeviceBuffer();
        args.seqstart_q_ptr    = group_mode ? qs_dev.GetDeviceBuffer() : nullptr;
        args.seqstart_k_ptr    = group_mode ? ks_dev.GetDeviceBuffer() : nullptr;
        args.batch             = 1;
        args.nhead_q           = 128;
        args.nhead_k           = 128 / r_qk;
        args.hdim_q            = 128;
        args.hdim_v            = 128;
        args.seqlen_q          = 2048;
        args.max_seqlen_q      = 2048;
        args.seqlen_k          = 16384;
        args.scale_s           = 0.0883883476f;
        args.stride_q          = 128 * 128;
        args.stride_k          = (128 / r_qk) * 128;
        args.stride_v          = (128 / r_qk) * 128;
        args.stride_o          = 128 * 128;
        args.nhead_stride_q    = 128;
        args.nhead_stride_k    = 128;
        args.nhead_stride_v    = 128;
        args.nhead_stride_o    = 128;
        args.batch_stride_q    = args.seqlen_q * args.stride_q;
        args.batch_stride_k    = args.seqlen_k * args.stride_k;
        args.batch_stride_v    = args.seqlen_k * args.stride_v;
        args.batch_stride_o    = args.seqlen_q * args.stride_o;
        args.mask_type         = static_cast<int>(mask_enum::no_mask);
        args.window_size_left  = -1;
        args.window_size_right = -1;

        auto [kargs, grids] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
        EXPECT_EQ(kargs.cluster_size, 2)
            << "group=" << group_mode << " max_cluster=" << max_cluster << " R=" << r_qk;
        EXPECT_EQ(kargs.cluster_q, 1)
            << "group=" << group_mode << " max_cluster=" << max_cluster << " R=" << r_qk;
        EXPECT_TRUE(Kernel::IsSupportedArgument(kargs, grids))
            << "group=" << group_mode << " max_cluster=" << max_cluster << " R=" << r_qk;
    };

    using ProbBatchN256 =
        typename ck_tile::test::Model<128, false, false, false, Data, 256, 128, 128>::Problem;
    using KernelBatchN256 = ck_tile::FmhaFwdKernel<
        ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<ProbBatchN256,
                                               ck_tile::FmhaTdmAsmPolicyFor<ProbBatchN256, 4>>,
        Epilogue>;
    using ProbGroupN256 =
        typename ck_tile::test::Model<128, true, false, false, Data, 256, 128, 128>::Problem;
    using KernelGroupN256 = ck_tile::FmhaFwdKernel<
        ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<ProbGroupN256,
                                               ck_tile::FmhaTdmAsmPolicyFor<ProbGroupN256, 4>>,
        Epilogue>;
    using ProbBatchN128 =
        typename ck_tile::test::Model<128, false, false, false, Data, 128, 128, 128>::Problem;
    using KernelBatchN128 = ck_tile::FmhaFwdKernel<
        ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<ProbBatchN128,
                                               ck_tile::FmhaTdmAsmPolicyFor<ProbBatchN128, 4>>,
        Epilogue>;
    using ProbGroupN128 =
        typename ck_tile::test::Model<128, true, false, false, Data, 128, 128, 128>::Problem;
    using KernelGroupN128 = ck_tile::FmhaFwdKernel<
        ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<ProbGroupN128,
                                               ck_tile::FmhaTdmAsmPolicyFor<ProbGroupN128, 4>>,
        Epilogue>;

    for(int mc : {2, 3})
    {
        for(int r_qk : {4, 8})
        {
            check_kernel(KernelBatchN256{}, false, mc, r_qk);
            check_kernel(KernelGroupN256{}, true, mc, r_qk);
            check_kernel(KernelBatchN128{}, false, mc, r_qk);
            check_kernel(KernelGroupN128{}, true, mc, r_qk);
        }
    }

    // Dispatch-level checks through public fmha_fwd() verifying generated dispatch honors
    // ScopedFmhaFwdTestMaxClusterOverride{2} with GPU output verification:
    //  (1) R=4 masked M128xN128 requires max_cluster >= 4 for hc4 -> falls back to _o2_qr_tdm_asm_.
    //  (2) R=4 no_mask M128xN128 downgrades to cluster_size=2 (hc2) inside _o2_hc4_qr_tdm_asm_
    //      and executes end-to-end on GPU (when physical get_max_cluster_size() >= 2).
    if(ck_tile::get_max_cluster_size() >= 2 &&
       ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0)
    {
        // (640 rows: shorter queries on a grid this small are qr_tdm_pingpong's)
        constexpr int b = 1, hq = 8, hk = 2, sq = 640, sk = 640, d = 128;
        const size_t q_elems = static_cast<size_t>(b) * sq * hq * d;
        const size_t k_elems = static_cast<size_t>(b) * sk * hk * d;
        auto make_nonconst   = [](std::uint64_t seed, float step) -> Data {
            seed ^= seed >> 33;
            seed *= 0xff51afd7ed558ccdULL;
            seed ^= seed >> 33;
            seed *= 0xc4ceb9fe1a85ec53ULL;
            seed ^= seed >> 33;
            const int bucket = static_cast<int>(seed & 31ULL) - 16;
            return ck_tile::type_convert<Data>(static_cast<float>(bucket) * step);
        };
        std::vector<Data> q_h(q_elems);
        std::vector<Data> k_h(k_elems);
        std::vector<Data> v_h(k_elems);
        for(int row = 0; row < sq; ++row)
            for(int h = 0; h < hq; ++h)
                for(int dim = 0; dim < d; ++dim)
                    q_h[static_cast<size_t>(row) * hq * d + static_cast<size_t>(h) * d + dim] =
                        make_nonconst(0x100001ULL + row * 65537ULL + h * 257ULL + dim, 0.125f);
        for(int row = 0; row < sk; ++row)
            for(int kh = 0; kh < hk; ++kh)
                for(int dim = 0; dim < d; ++dim)
                {
                    const size_t idx =
                        static_cast<size_t>(row) * hk * d + static_cast<size_t>(kh) * d + dim;
                    k_h[idx] =
                        make_nonconst(0x200002ULL + row * 65537ULL + kh * 257ULL + dim, 0.125f);
                    v_h[idx] =
                        make_nonconst(0x300003ULL + row * 65537ULL + kh * 257ULL + dim, 0.03125f);
                }
        const Data nan_val = ck_tile::type_convert<Data>(std::numeric_limits<float>::quiet_NaN());
        std::vector<Data> o_h(q_elems, nan_val);

        ck_tile::DeviceMem q_d(q_elems * sizeof(Data));
        ck_tile::DeviceMem k_d(k_elems * sizeof(Data));
        ck_tile::DeviceMem v_d(k_elems * sizeof(Data));
        ck_tile::DeviceMem o_d(q_elems * sizeof(Data));
        q_d.ToDevice(q_h.data());
        k_d.ToDevice(k_h.data());
        v_d.ToDevice(v_h.data());

        fmha_fwd_traits traits{};
        traits.hdim_q        = d;
        traits.hdim_v        = d;
        traits.data_type     = kDataType;
        traits.is_group_mode = false;
        traits.is_v_rowmajor = true;
        traits.bias_type     = bias_enum::no_bias;
        traits.has_lse       = false;
        traits.qscale_type   = quant_scale_enum::no_scale;

        std::string selected_kernel;
        fmha_fwd_args args{};
        args.selected_kernel_name = &selected_kernel;
        args.q_ptr                = q_d.GetDeviceBuffer();
        args.k_ptr                = k_d.GetDeviceBuffer();
        args.v_ptr                = v_d.GetDeviceBuffer();
        args.o_ptr                = o_d.GetDeviceBuffer();
        args.batch                = b;
        args.nhead_q              = hq;
        args.nhead_k              = hk;
        args.hdim_q               = d;
        args.hdim_v               = d;
        args.seqlen_q             = sq;
        args.max_seqlen_q         = sq;
        args.seqlen_k             = sk;
        args.scale_s              = 0.0883883476f;
        args.stride_q             = hq * d;
        args.stride_k             = hk * d;
        args.stride_v             = hk * d;
        args.stride_o             = hq * d;
        args.nhead_stride_q       = d;
        args.nhead_stride_k       = d;
        args.nhead_stride_v       = d;
        args.nhead_stride_o       = d;
        args.batch_stride_q       = sq * args.stride_q;
        args.batch_stride_k       = sk * args.stride_k;
        args.batch_stride_v       = sk * args.stride_v;
        args.batch_stride_o       = sq * args.stride_o;

        const float tol    = std::is_same_v<Data, ck_tile::half_t> ? 3e-3f : 1.5e-2f;
        auto verify_output = [&](const char* label, bool causal_top_left) {
            o_d.FromDevice(o_h.data());
            for(int row = 0; row < sq; ++row)
            {
                const int k_hi = causal_top_left ? std::min(sk, row + 1) : sk;
                for(int h = 0; h < hq; ++h)
                {
                    const int kh = h / (hq / hk);
                    std::vector<float> scores(static_cast<size_t>(k_hi));
                    float max_s = -std::numeric_limits<float>::infinity();
                    for(int kc = 0; kc < k_hi; ++kc)
                    {
                        float acc = 0.0f;
                        for(int dim = 0; dim < d; ++dim)
                            acc += ck_tile::type_convert<float>(
                                       q_h[static_cast<size_t>(row) * hq * d +
                                           static_cast<size_t>(h) * d + dim]) *
                                   ck_tile::type_convert<float>(
                                       k_h[static_cast<size_t>(kc) * hk * d +
                                           static_cast<size_t>(kh) * d + dim]);
                        scores[static_cast<size_t>(kc)] = acc * args.scale_s;
                        max_s = std::max(max_s, scores[static_cast<size_t>(kc)]);
                    }
                    std::array<float, d> ref{};
                    float sum_p = 0.0f;
                    for(int kc = 0; kc < k_hi; ++kc)
                    {
                        const float p = std::exp(scores[static_cast<size_t>(kc)] - max_s);
                        sum_p += p;
                        for(int dim = 0; dim < d; ++dim)
                            ref[static_cast<size_t>(dim)] +=
                                p * ck_tile::type_convert<float>(
                                        v_h[static_cast<size_t>(kc) * hk * d +
                                            static_cast<size_t>(kh) * d + dim]);
                    }
                    for(int dim = 0; dim < d; ++dim)
                    {
                        const float got =
                            ck_tile::type_convert<float>(o_h[static_cast<size_t>(row) * hq * d +
                                                             static_cast<size_t>(h) * d + dim]);
                        ASSERT_TRUE(std::isfinite(got))
                            << label << " row=" << row << " h=" << h << " d=" << dim;
                        ASSERT_NEAR(got, ref[static_cast<size_t>(dim)] / sum_p, tol)
                            << label << " row=" << row << " h=" << h << " d=" << dim;
                    }
                }
            }
        };

        ck_tile::ScopedFmhaFwdTestMaxClusterOverride mc_guard{2};
        ck_tile::ScopedFmhaFwdTestTopologyOverride topo_guard{256u, 8u, true};
        ck_tile::stream_config sc{nullptr, false, 0, 0, 1};

        // (1) Masked R=4 -> unclustered _o2_qr_tdm_asm_.
        std::fill(o_h.begin(), o_h.end(), nan_val);
        o_d.ToDevice(o_h.data());
        selected_kernel.clear();
        traits.mask_type           = mask_enum::mask_top_left;
        args.mask_type             = static_cast<int>(mask_enum::mask_top_left);
        args.window_size_left      = -1;
        args.window_size_right     = 0;
        const float elapsed_masked = fmha_fwd(traits, args, sc);
        ASSERT_GE(elapsed_masked, 0.0f);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(selected_kernel.find("_o2_qr_tdm_asm_"), std::string::npos) << selected_kernel;
        EXPECT_EQ(selected_kernel.find("_hc4_"), std::string::npos) << selected_kernel;
        verify_output("MaxCluster2MaskedFallbackHc1", true);

        // (2) Unmasked R=4 -> _o2_hc4_qr_tdm_asm_ downgraded to cluster_size=2 (hc2) on GPU.
        std::fill(o_h.begin(), o_h.end(), nan_val);
        o_d.ToDevice(o_h.data());
        selected_kernel.clear();
        traits.mask_type        = mask_enum::no_mask;
        args.mask_type          = static_cast<int>(mask_enum::no_mask);
        args.window_size_left   = -1;
        args.window_size_right  = -1;
        const float elapsed_hc2 = fmha_fwd(traits, args, sc);
        ASSERT_GE(elapsed_hc2, 0.0f);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(selected_kernel.find("_o2_hc4_qr_tdm_asm_"), std::string::npos)
            << selected_kernel;
        verify_output("MaxCluster2NoMaskDowngradeHc2", false);
    }
}

} // namespace
