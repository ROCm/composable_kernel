// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "example/ck_tile/01_fmha/fmha_fwd_head_grouping.hpp"
#include "example/ck_tile/01_fmha/fmha_fwd_runner.hpp"

#include "gtest/gtest.h"

#ifndef DataTypeConfig
#define DataTypeConfig FmhaFwdFp16 // or FmhaFwdBf16 / FmhaFwdFp8Bf16 / FmhaFwdFp32
#endif

using ::testing::Bool;
using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;

template <typename T>
struct TestConfigs
{
    static constexpr auto HDimValues = std::array{
        std::tuple{32, -1},
        std::tuple{64, -1},
        std::tuple{96, 128},
        std::tuple{128, -1},
        std::tuple{192, 128},
        std::tuple{192, -1},
        std::tuple{256, -1},
    };
    static constexpr auto SplitKVHDimValues = std::array{
        std::tuple{32, -1},
        std::tuple{64, -1},
        std::tuple{96, -1},
        std::tuple{128, -1},
        std::tuple{256, -1},
    };
    static constexpr auto AppendKVHDimValues = std::array{
        std::tuple{32, -1}, std::tuple{64, -1}, std::tuple{128, -1}, std::tuple{256, -1}};
    static constexpr auto ModeValues        = std::array{mode_enum::batch, mode_enum::group};
    static constexpr auto IsVRowmajorValues = std::array{true};
    static constexpr auto qscale_str        = "n";
    static constexpr auto QScaleValues      = std::array{"n"};
    static constexpr bool def_lse           = true;
    static constexpr bool def_is_v_rowmajor = true;
    static constexpr auto init_method       = "uf";
    static int adjust_seqlen(int seqlen) { return seqlen; }
    static int adjust_hdim(int hdim)
    {
        return hdim < 0 ? hdim : ck_tile::integer_least_multiple(hdim, 8);
    }
};

template <>
struct TestConfigs<FmhaFwdFp8Bf16>
{
    static constexpr auto HDimValues =
        std::array{std::tuple{64, -1}, std::tuple{128, -1}, std::tuple{256, -1}};
    static constexpr auto SplitKVHDimValues  = std::array{std::tuple{64, -1}, std::tuple{128, -1}};
    static constexpr auto AppendKVHDimValues = std::array{std::tuple{64, -1}, std::tuple{128, -1}};
    static constexpr auto ModeValues         = std::array{mode_enum::batch, mode_enum::group};
    static constexpr auto IsVRowmajorValues  = std::array{true};
    static constexpr auto qscale_str         = "pt";
    static constexpr auto QScaleValues       = std::array{"n", "pt", "ph", "bs"};
    static constexpr bool def_lse            = false;
    static constexpr bool def_is_v_rowmajor  = true;
    static constexpr auto init_method        = "3";
    // When there are no fp8 instances with padding, pad seqlen to avoid skipping most of the tests:
    // return ck_tile::integer_least_multiple(seqlen, 128);
    static int adjust_seqlen(int seqlen) { return seqlen; }
    static int adjust_hdim(int hdim)
    {
        return hdim < 0 ? hdim : ck_tile::integer_least_multiple(hdim, 16);
    }
};

// d=128 is the only head dim the whole fp8 family shares; fp8 has no d=64 tile. No
// splitkv/appendkv instances are generated, and all four quantization scales exist here.
struct Fp8FamilyTestConfigs
{
    static constexpr auto HDimValues         = std::array{std::tuple{128, -1}};
    static constexpr auto SplitKVHDimValues  = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto AppendKVHDimValues = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto ModeValues         = std::array{mode_enum::batch, mode_enum::group};
    static constexpr auto IsVRowmajorValues  = std::array{true};
    static constexpr auto qscale_str         = "pt";
    static constexpr auto QScaleValues       = std::array{"n", "pt", "ph", "bs"};
    static constexpr bool def_lse            = false;
    static constexpr bool def_is_v_rowmajor  = true;
    static constexpr auto init_method        = "3";
    static int adjust_seqlen(int seqlen) { return seqlen; }
    static int adjust_hdim(int hdim)
    {
        return hdim < 0 ? hdim : ck_tile::integer_least_multiple(hdim, 16);
    }
};

template <>
struct TestConfigs<FmhaFwdFp8> : Fp8FamilyTestConfigs
{
};

template <>
struct TestConfigs<FmhaFwdMxFp8>
{
    static constexpr auto HDimValues         = std::array{std::tuple{128, -1}, std::tuple{256, -1}};
    static constexpr auto SplitKVHDimValues  = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto AppendKVHDimValues = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto ModeValues         = std::array{mode_enum::batch, mode_enum::group};
    static constexpr auto IsVRowmajorValues  = std::array{false};
    static constexpr auto qscale_str         = "mx";
    static constexpr auto QScaleValues       = std::array{"mx"};
    static constexpr bool def_lse            = true;
    static constexpr bool def_is_v_rowmajor  = false;
    static constexpr auto init_method        = "3";
    static int adjust_seqlen(int seqlen) { return seqlen; }
    static int adjust_hdim(int hdim)
    {
        return hdim < 0 ? hdim : ck_tile::integer_least_multiple(hdim, 16);
    }
};

// MXFP8 with a BF16 O exists only on gfx125x (qr_tdm and qr_tdm_fp8_sched), which takes
// row-major V; qr_tdm_fp8_sched d64/d256 run in the Hdim suites.
template <>
struct TestConfigs<FmhaFwdMxFp8Bf16> : TestConfigs<FmhaFwdMxFp8>
{
    static constexpr auto HDimValues        = std::array{std::tuple{128, -1}};
    static constexpr auto IsVRowmajorValues = std::array{true};
    static constexpr bool def_is_v_rowmajor = true;
};

template <>
struct TestConfigs<FmhaFwdMxFp4>
{
    static constexpr auto HDimValues         = std::array{std::tuple{128, -1}, std::tuple{256, -1}};
    static constexpr auto SplitKVHDimValues  = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto AppendKVHDimValues = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto ModeValues         = std::array{mode_enum::batch, mode_enum::group};
    static constexpr auto IsVRowmajorValues  = std::array{false};
    static constexpr auto qscale_str         = "mx";
    static constexpr auto QScaleValues       = std::array{"mx"};
    static constexpr bool def_lse            = true;
    static constexpr bool def_is_v_rowmajor  = false;
    static constexpr auto init_method        = "3";
    static int adjust_seqlen(int seqlen)
    {
        return seqlen < 0 ? seqlen : ck_tile::integer_least_multiple(seqlen, 2);
    }
    static int adjust_hdim(int hdim)
    {
        return hdim < 0 ? hdim : ck_tile::integer_least_multiple(hdim, 32);
    }
};

template <>
struct TestConfigs<FmhaFwdFp32>
{
    static constexpr auto HDimValues = std::array{
        std::tuple{32, -1},
        std::tuple{48, -1},
        std::tuple{64, -1},
        std::tuple{96, 128},
        std::tuple{128, -1},
        std::tuple{192, -1},
        std::tuple{256, -1},
    };
    static constexpr auto SplitKVHDimValues  = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto AppendKVHDimValues = std::array<std::tuple<int, int>, 0>{};
    static constexpr auto ModeValues         = std::array{mode_enum::batch, mode_enum::group};
    static constexpr auto IsVRowmajorValues  = std::array{true};
    static constexpr auto qscale_str         = "n";
    static constexpr auto QScaleValues       = std::array{"n"};
    static constexpr bool def_lse            = true;
    static constexpr bool def_is_v_rowmajor  = true;
    static constexpr auto init_method        = "uf";
    static int adjust_seqlen(int seqlen) { return seqlen; }
    static int adjust_hdim(int hdim) { return hdim; }
};

static auto HDimValues         = ValuesIn(TestConfigs<DataTypeConfig>::HDimValues);
static auto SplitKVHDimValues  = ValuesIn(TestConfigs<DataTypeConfig>::SplitKVHDimValues);
static auto AppendKVHDimValues = ValuesIn(TestConfigs<DataTypeConfig>::AppendKVHDimValues);
static auto ModeValues         = ValuesIn(TestConfigs<DataTypeConfig>::ModeValues);
static auto IsVRowmajorValues  = ValuesIn(TestConfigs<DataTypeConfig>::IsVRowmajorValues);
#ifdef CK_TILE_TEST_FMHA_QSCALE_SWEEP
static auto QScaleValues = ValuesIn(TestConfigs<DataTypeConfig>::QScaleValues);
#endif
constexpr static auto qscale_str = TestConfigs<DataTypeConfig>::qscale_str;
#ifdef CK_TILE_TEST_FMHA_NO_LSE
constexpr bool def_lse = false;
#else
constexpr bool def_lse = TestConfigs<DataTypeConfig>::def_lse;
#endif
constexpr bool def_is_v_rowmajor = TestConfigs<DataTypeConfig>::def_is_v_rowmajor;
constexpr auto init_method       = TestConfigs<DataTypeConfig>::init_method;
int adjust_seqlen(int seqlen) { return TestConfigs<DataTypeConfig>::adjust_seqlen(seqlen); }
int adjust_hdim(int hdim) { return TestConfigs<DataTypeConfig>::adjust_hdim(hdim); }

// Random seed used for initializing input tensors. 0 for non-deterministic seed
CK_TILE_DECLARE_ENV_VAR(CK_TILE_TEST_SEED, uint64_t, 123456)

// Whether to run long tests (from smoke_test_fwd.sh)
CK_TILE_DECLARE_ENV_VAR_BOOL(CK_TILE_FMHA_LONG_TESTS)

#define CHECK_RESULT(result)                                      \
    do                                                            \
    {                                                             \
        if(result == fwd_result::no_instance)                     \
            GTEST_SKIP() << "No instance for current parameters"; \
        ASSERT_EQ(result, fwd_result::success);                   \
    } while(0)

// For the qr_tdm split-kv suites: gfx1250 fp16/bf16 has an instance for every
// case they run, so no_instance there means codegen dropped one and must fail.
#define CHECK_SPLITKV_RESULT(result)                                              \
    do                                                                            \
    {                                                                             \
        if(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value && \
           ck_tile::is_gfx125_supported())                                        \
            ASSERT_EQ(result, fwd_result::success);                               \
        else                                                                      \
            CHECK_RESULT(result);                                                 \
    } while(0)

const ck_tile::stream_config stream_config{
    nullptr, // stream_id_
    false,   // time_kernel_
    1,       // log_level_
    0,       // cold_niters_
    1,       // nrepeat_
    true,    // is_gpu_timer_
    false,   // flush_cache_
    1,       // rotating_count_
};

#define COMMON_ARGS_INIT(init)                                                               \
    init, static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))), 1, 0, 1, \
        stream_config

#define COMMON_ARGS COMMON_ARGS_INIT(init_method)

auto EnableTestIf(bool condition)
{
    return ValuesIn(condition ? std::vector<bool>{true} : std::vector<bool>{});
}

class AllLong : public TestWithParam<
                    std::tuple<bool,
                               std::tuple<int, int>,
                               bool,
                               bool,
                               mode_enum,
                               bool,
                               std::string,
                               float,
                               std::tuple<int, int, int, int, int, int, int, int, std::string>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AllLong);

// Test cases from example/ck_tile/01_fmha/script/smoke_test_fwd.sh

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    AllLong,
    Combine(EnableTestIf(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_FMHA_LONG_TESTS))),
            HDimValues,
            Bool(),
            IsVRowmajorValues,
            ModeValues,
            Bool(),
            Values("n", "e", "a"),
            Values(0.0f, 0.2f),
            Values(std::tuple{2, 2, 1, 16, -1, 55, 256, -1, "0"},
                   std::tuple{1, 3, -1, -1, -1, 100, 51, -1, "0"},
                   std::tuple{2, 1, -1, 16, -1, 99, 256, -1, "1"},
                   std::tuple{1, 2, 1, -1, -1, 1024, 256, -1, "2"},
                   std::tuple{2, 1, -1, -1, 24, 3, 99, -1, "2"},
                   std::tuple{3, 2, 1, -1, -1, 200, 520, -1, "t:128,30"},
                   std::tuple{2, 1, -1, -1, -1, 99, 32, -1, "b:4,35"},
                   std::tuple{1, 2, 1, -1, -1, 33, 0, -1, "2"},
                   std::tuple{1, 2, 1, -1, -1, 1, 10, 32, "2"},
                   // d=128 on gfx1250: both sides of 2048 query rows, where qr_tdm goes from
                   // the 64-row to the 128-row tile on the data types that still run qr_tdm
                   // (fp16/bf16 run qr_tdm_pingpong at both lengths)
                   std::tuple{1, 2, 1, 128, 128, 512, 512, -1, "0"},
                   std::tuple{1, 2, 1, 128, 128, 2048, 2048, -1, "0"})));

TEST_P(AllLong, DataTypeConfig)
{
    auto [_, hdims, perm, is_v_rowmajor, mode, lse, bias_str, p_drop, dims_mask] = GetParam();
    auto [hdim_q, hdim_v]                                                        = hdims;
    auto [batch, nhead, nhead_k, hdim_q_, hdim_v_, seqlen_q, seqlen_k, seqlen_kpad, mask_str] =
        dims_mask;

    hdim_q = hdim_q_ == -1 ? hdim_q : hdim_q_;
    hdim_v = hdim_v_ == -1 ? hdim_v : hdim_v_;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,             // seqlen_knew
                                               {-1},          // seqlen_qpads
                                               {seqlen_kpad}, // seqlen_kpads
                                               {},            // q_eff_lens_per_batch
                                               {},            // kv_eff_lens_per_batch
                                               0,             // rotary_dim
                                               perm,          // i_perm
                                               perm,          // o_perm
                                               0,             // scale_s
                                               0,             // logits_soft_cap
                                               is_v_rowmajor, // is_v_rowmajor
                                               lse,           // lse
                                               0,             // page_block_size
                                               false,         // use_cache_batch_idx
                                               bias_str,      // bias_str
                                               p_drop,        // p_drop
                                               123,           // drop_seed
                                               1024,          // drop_offset
                                               false,         // drop_prefs
                                               mask_str,      // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

TEST(TestCkTileFmhaFwd, QrTdmLdsArenaDecode)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm LDS arena is only supported on gfx1250";

        std::string selected_kernel;
        auto decode = fmha_fwd_run<DataTypeConfig>(mode_enum::batch,
                                                   1,
                                                   4,
                                                   2,
                                                   {127},
                                                   {509},
                                                   128,
                                                   128,
                                                   0,
                                                   {-1},
                                                   {-1},
                                                   {},
                                                   {},
                                                   0,
                                                   true,
                                                   true,
                                                   0,
                                                   0,
                                                   true,
                                                   false,
                                                   0,
                                                   false,
                                                   "n",
                                                   0.0f,
                                                   0,
                                                   0,
                                                   false,
                                                   "0",
                                                   qscale_str,
                                                   true,
                                                   1,
                                                   COMMON_ARGS,
                                                   std::nullopt,
                                                   &selected_kernel);
        ASSERT_EQ(decode, fwd_result::success);
        EXPECT_NE(selected_kernel.find("_qr_tdm_"), std::string::npos);
    }
}

TEST(TestCkTileFmhaFwd, QrTdmLdsArenaPrefill)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm LDS arena is only supported on gfx1250";

        std::string selected_kernel;
        auto result = fmha_fwd_run<DataTypeConfig>(mode_enum::batch,
                                                   1,
                                                   4,
                                                   2,
                                                   {2049},
                                                   {2177},
                                                   128,
                                                   128,
                                                   0,
                                                   {-1},
                                                   {-1},
                                                   {},
                                                   {},
                                                   0,
                                                   true,
                                                   true,
                                                   0,
                                                   0,
                                                   true,
                                                   true,
                                                   0,
                                                   false,
                                                   "a:1",
                                                   0.0f,
                                                   0,
                                                   0,
                                                   false,
                                                   "1",
                                                   qscale_str,
                                                   true,
                                                   1,
                                                   COMMON_ARGS,
                                                   std::nullopt,
                                                   &selected_kernel);
        ASSERT_EQ(result, fwd_result::success);
        EXPECT_NE(selected_kernel.find("_qr_tdm_"), std::string::npos);
    }
}

// Batch-mode XCD remap of the block index (gfx1250): 3 batches, seqlen_q 300, so
// 3 (bm0=128) or 5 (bm0=64) m-tiles per (batch, head) on grids that are not a
// multiple of the XCD count, where the remap is not the identity. Each case names
// the GetTileIndex branch it reaches. Square causal bhsd grids take the
// batch-local causal order instead, hence seqlen_k 400 for the bhsd causal case.
// Masked bshd grids remap only with at least 8 (batch, head) rows per m-tile: 3 x
// 16 heads covers both m-tile counts, 3 x 5 neither.
class BatchXCDRemap
    : public TestWithParam<
          std::tuple<bool, int, int, std::vector<int>, std::vector<int>, const char*>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    BatchXCDRemap,
    // bhsd/bshd, nhead, seqlen_k, q_eff_lens, kv_eff_lens, mask
    Values(
        // bhsd remap
        std::tuple{true, 5, 300, std::vector<int>{}, std::vector<int>{}, "0"},
        std::tuple{true, 5, 400, std::vector<int>{}, std::vector<int>{}, "2"},
        // bshd remap
        std::tuple{false, 5, 300, std::vector<int>{}, std::vector<int>{}, "0"},
        std::tuple{false, 16, 300, std::vector<int>{}, std::vector<int>{}, "2"},
        // bshd masked, too few heads per m-tile: round-robin
        std::tuple{false, 5, 300, std::vector<int>{}, std::vector<int>{}, "2"},
        // per-batch lengths: round-robin, early exit past each batch's seqlen_q
        std::tuple{true, 5, 300, std::vector<int>{300, 64, 1}, std::vector<int>{300, 100, 7}, "0"},
        std::tuple{
            false, 16, 300, std::vector<int>{300, 64, 1}, std::vector<int>{300, 100, 7}, "2"}));

TEST_P(BatchXCDRemap, DataTypeConfig)
{
    auto [perm, nhead, seqlen_k, q_eff_lens, kv_eff_lens, mask_str] = GetParam();

    auto result = fmha_fwd_run<DataTypeConfig>(mode_enum::batch,
                                               3, // batch
                                               nhead,
                                               -1, // nhead_k
                                               {adjust_seqlen(300)},
                                               {adjust_seqlen(seqlen_k)},
                                               adjust_hdim(128),
                                               adjust_hdim(128),
                                               0,    // seqlen_knew
                                               {-1}, // seqlen_qpads
                                               {-1}, // seqlen_kpads
                                               q_eff_lens,
                                               kv_eff_lens,
                                               0,    // rotary_dim
                                               perm, // i_perm
                                               perm, // o_perm
                                               0,    // scale_s
                                               0,    // logits_soft_cap
                                               def_is_v_rowmajor,
                                               def_lse,
                                               0,     // page_block_size
                                               false, // use_cache_batch_idx
                                               "n",   // bias_str
                                               0.0f,  // p_drop
                                               0,     // drop_seed
                                               0,     // drop_offset
                                               false, // drop_prefs
                                               mask_str,
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

// The grid on which d128 fp16/bf16 prefill runs qr_tdm_pingpong on this device
// (gfx125_qr_tdm_pingpong_prefill_range in fmha_fwd.py): two (batch, head) pairs a CU, by the batch
// in batch mode and by the head count for group_batch sequences in group mode. (The ALiBi cases
// without a mask rescale o_acc and l on every trip: every K tile raises the steep heads' row maxima
// past the rebase threshold.)
std::pair<int, int> PingPongGrid(mode_enum mode, int nhead, int group_batch = 2)
{
    int device = 0;
    hipDeviceProp_t props{};
    EXPECT_EQ(hipGetDevice(&device), hipSuccess);
    EXPECT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
    const int pairs = 2 * props.multiProcessorCount;
    if(mode == mode_enum::batch)
        return {ck_tile::integer_divide_ceil(pairs, nhead), nhead};
    return {group_batch, ck_tile::integer_divide_ceil(pairs, group_batch)};
}

// max_seqlen_q <= 16 takes qr_tdm_pingpong's 16-row tile, which spends its warps on N
// instead of M and so sends S through LDS on its way from gemm_0 to gemm_1. A
// distribution mismatch there permutes P's columns within a row: the row sums, and so
// the LSE, stay right while O is wrong, so O is what these cases check. seqlen_k covers
// a tile multiple and a padded tail; the masks cover the causal and windowed paths. The
// grid is sized as for QrTdmPingPong; group mode packs 2 sequences of 8 rows.
class QrTdmShortQuery : public TestWithParam<std::tuple<mode_enum, int, int, const char*>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QrTdmShortQuery,
                         // mode, seqlen_q, seqlen_k, mask
                         Values(std::tuple{mode_enum::batch, 1, 509, "0"},
                                std::tuple{mode_enum::batch, 8, 64, "0"},
                                std::tuple{mode_enum::batch, 16, 509, "1"},
                                std::tuple{mode_enum::batch, 8, 509, "2"},
                                std::tuple{mode_enum::batch, 16, 64, "t:50,64"},
                                std::tuple{mode_enum::group, 8, 509, "2"}));

TEST_P(QrTdmShortQuery, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_pingpong is only supported on gfx1250";

        auto [mode, seqlen_q, seqlen_k, mask_str] = GetParam();
        const auto [batch, nhead]                 = PingPongGrid(mode, 4, 2);

        std::string selected_kernel;
        // MHA: pack-GQA would fold the heads into seqlen_q and move the tile choice.
        auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                                   batch,
                                                   nhead,
                                                   -1,
                                                   {seqlen_q},
                                                   {seqlen_k},
                                                   128,
                                                   128,
                                                   0,
                                                   {-1},
                                                   {-1},
                                                   {},
                                                   {},
                                                   0,
                                                   true,
                                                   true,
                                                   0,
                                                   0,
                                                   true,
                                                   true,
                                                   0,
                                                   false,
                                                   "n",
                                                   0.0f,
                                                   0,
                                                   0,
                                                   false,
                                                   mask_str,
                                                   qscale_str,
                                                   true,
                                                   1,
                                                   COMMON_ARGS,
                                                   std::nullopt,
                                                   &selected_kernel);
        ASSERT_EQ(result, fwd_result::success);
        EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;
        // the 16-row tile (128 or 256 keys a trip)
        EXPECT_NE(selected_kernel.find("_b16x"), std::string::npos) << selected_kernel;
    }
}

// K and V passed as one tensor (same buffer and strides) take qr_tdm_kvshared up to 16
// query rows, on any grid: each K/V tile is staged once and read by both gemms. seqlen_k
// covers one partial tile, a tile multiple and a padded tail over many tiles (both LDS
// buffers in turn); the masks cover the causal and windowed paths, LSE, bias and ALiBi the
// row-max frame. Group mode packs 2 sequences of 8 rows (this runner passes the packed
// length as max_seqlen_q). Head dims 128 and 256. A sink logit seeds one warp's row max.
// hdim, mode, batch, seqlen_q, seqlen_k, mask, bias, lse, BHSD, sink
class QrTdmKVShared
    : public TestWithParam<
          std::tuple<int, mode_enum, int, int, int, const char*, const char*, bool, bool, int>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QrTdmKVShared,
    Values(std::tuple{128, mode_enum::batch, 1, 16, 1, "0", "n", true, true, 0},
           std::tuple{128, mode_enum::batch, 4, 16, 64, "0", "n", true, true, 0},
           std::tuple{128, mode_enum::batch, 37, 16, 4097, "0", "n", true, true, 0},
           std::tuple{128, mode_enum::batch, 5, 1, 509, "0", "n", false, false, 0},
           std::tuple{128, mode_enum::batch, 3, 16, 1000, "2", "n", true, true, 0},
           std::tuple{128, mode_enum::batch, 3, 16, 700, "t:50,64", "n", false, false, 0},
           std::tuple{128, mode_enum::batch, 3, 16, 700, "0", "a", true, true, 0},
           std::tuple{128, mode_enum::batch, 3, 16, 700, "0", "e", true, false, 0},
           std::tuple{128, mode_enum::group, 2, 8, 509, "2", "n", true, true, 0},
           std::tuple{256, mode_enum::batch, 4, 16, 1, "0", "n", true, true, 0},
           std::tuple{256, mode_enum::batch, 37, 16, 4097, "0", "n", true, false, 0},
           std::tuple{256, mode_enum::batch, 3, 16, 1000, "2", "n", false, true, 0},
           std::tuple{256, mode_enum::group, 2, 8, 509, "t:50,64", "a", true, true, 0},
           // one warp per workgroup: 2 heads x 1280 batches give 10 workgroups per CU on
           // up to 256 CUs
           std::tuple{128, mode_enum::batch, 1280, 16, 100, "0", "n", true, true, 0},
           std::tuple{128, mode_enum::batch, 1280, 9, 77, "t:50,64", "e", true, false, 1},
           // sink
           std::tuple{128, mode_enum::batch, 3, 16, 700, "0", "n", true, true, 1},
           std::tuple{256, mode_enum::batch, 3, 16, 1000, "2", "n", true, false, 1}));

TEST_P(QrTdmKVShared, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_kvshared is only supported on gfx1250";

        auto [hdim, mode, batch, seqlen_q, seqlen_k, mask_str, bias_str, lse, perm, sink] =
            GetParam();

        std::string selected_kernel;
        auto result = fmha_fwd_run<DataTypeConfig>(
            mode,
            batch,
            2,
            -1,
            {seqlen_q},
            {seqlen_k},
            hdim,
            hdim,
            0,
            {-1},
            {-1},
            {},
            {},
            0,
            perm,
            perm,
            0,
            0,
            true,
            lse,
            0,
            false,
            bias_str,
            0.0f,
            0,
            0,
            false,
            mask_str,
            qscale_str,
            true,
            1,
            init_method,
            static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
            1,
            sink,
            1,
            stream_config,
            std::nullopt,
            &selected_kernel,
            true); // kv_shared
        ASSERT_EQ(result, fwd_result::success);
        EXPECT_NE(selected_kernel.find("_qr_tdm_kvshared_"), std::string::npos) << selected_kernel;
        EXPECT_NE(selected_kernel.find("_b16x"), std::string::npos) << selected_kernel;
    }
}

class QrTdmPingPong
    : public TestWithParam<
          std::tuple<mode_enum, int, int, int, const char*, const char*, bool, const char*, bool>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QrTdmPingPong,
    // mode, nhead (group mode: from the grid), seqlen_q, seqlen_k, mask, bias, lse, name part,
    // BHSD (i_perm/o_perm; BSHD otherwise)
    Values(std::tuple{mode_enum::batch, 4, 64, 64, "0", "n", true, "_npad_", false},
           std::tuple{mode_enum::batch, 4, 64, 100, "0", "n", true, "_npad_", false},
           std::tuple{mode_enum::batch, 4, 64, 100, "0", "e", true, "_pssk_", false},
           // a bias comes with the sequence padding only, aligned lengths too
           std::tuple{mode_enum::batch, 4, 64, 128, "0", "e", true, "_pssk_", false},
           std::tuple{mode_enum::batch, 8, 64, 192, "0", "a", true, "_alibi_", false},
           std::tuple{mode_enum::batch, 8, 64, 192, "0", "a", false, "_alibi_", false},
           std::tuple{mode_enum::batch, 4, 232, 232, "t:50,64", "n", true, "_mask_", false},
           std::tuple{mode_enum::batch, 8, 100, 100, "2", "n", false, "_mc_", false},
           std::tuple{mode_enum::group, 4, 50, 100, "2", "n", true, "", false},
           std::tuple{mode_enum::group, 4, 192, 192, "2", "e", true, "_bias_", false},
           std::tuple{mode_enum::batch, 4, 64, 64, "0", "n", true, "_npad_", true},
           std::tuple{mode_enum::batch, 8, 64, 192, "0", "a", true, "_alibi_", true},
           std::tuple{mode_enum::group, 4, 50, 100, "2", "n", true, "", true}));

TEST_P(QrTdmPingPong, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_pingpong is only supported on gfx1250";

        auto [mode, nhead_hint, seqlen_q, seqlen_k, mask_str, bias_str, lse, tag, perm] =
            GetParam();
        const auto [batch, nhead] = PingPongGrid(mode, nhead_hint);

        std::string selected_kernel;
        auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                                   batch,
                                                   nhead,
                                                   -1,
                                                   {seqlen_q},
                                                   {seqlen_k},
                                                   128,
                                                   128,
                                                   0,
                                                   {-1},
                                                   {-1},
                                                   {},
                                                   {},
                                                   0,
                                                   perm,
                                                   perm,
                                                   0,
                                                   0,
                                                   true,
                                                   lse,
                                                   0,
                                                   false,
                                                   bias_str,
                                                   0.0f,
                                                   0,
                                                   0,
                                                   false,
                                                   mask_str,
                                                   qscale_str,
                                                   true,
                                                   1,
                                                   COMMON_ARGS,
                                                   std::nullopt,
                                                   &selected_kernel);
        ASSERT_EQ(result, fwd_result::success);
        // the 64-row tile; bias and ALiBi run on the general 128-row tile (codegen's
        // qr_tdm_pingpong_tile_takes)
        EXPECT_NE(selected_kernel.find(std::string(bias_str) == "n" ? "_b64x" : "_b128x"),
                  std::string::npos)
            << selected_kernel;
        EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;
        EXPECT_NE(selected_kernel.find(tag), std::string::npos) << selected_kernel;
    }
}

// qr_tdm_pingpong with a sink, and below d128: the dpad/dvpad instances, whose O goes
// through the LDS-shuffle epilogue with a padded N. Same grids as QrTdmPingPong.
class QrTdmPingPongEdges
    : public TestWithParam<std::tuple<int, int, const char*, const char*, int, const char*>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QrTdmPingPongEdges,
                         // hdim_q, hdim_v, mask, bias, init_sink, name part
                         Values(std::tuple{128, 128, "0", "n", 1, "_sink"},
                                std::tuple{128, 128, "t:50,64", "n", 1, "_sink"},
                                // a padded head dim: the fully padded instance
                                // (codegen's qr_tdm_pingpong_tile_takes)
                                std::tuple{120, 120, "2", "n", 0, "_psskddv_"},
                                std::tuple{128, 120, "0", "e", 0, "_psskddv_"}));

TEST_P(QrTdmPingPongEdges, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_pingpong is only supported on gfx1250";

        auto [hdim_q, hdim_v, mask_str, bias_str, init_sink, tag] = GetParam();
        const auto [batch, nhead] = PingPongGrid(mode_enum::batch, 4);

        std::string selected_kernel;
        auto result = fmha_fwd_run<DataTypeConfig>(
            mode_enum::batch,
            batch,
            nhead,
            -1,
            {100},
            {300},
            hdim_q,
            hdim_v,
            0,
            {-1},
            {-1},
            {},
            {},
            0,
            false,
            false,
            0,
            0,
            true,
            true, // lse
            0,
            false,
            bias_str,
            0.0f,
            0,
            0,
            false,
            mask_str,
            qscale_str,
            true,
            1,
            init_method,
            static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
            1, // do_validation
            init_sink,
            1, // pack_gqa
            stream_config,
            std::nullopt,
            &selected_kernel);
        ASSERT_EQ(result, fwd_result::success);
        EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;
        EXPECT_NE(selected_kernel.find(tag), std::string::npos) << selected_kernel;
    }
}

// A run of fmha_fwd with a mask and no other feature, for the suites below.
fwd_result RunMaskedFwd(mode_enum mode,
                        int batch,
                        int nhead,
                        int nhead_k,
                        const std::vector<ck_tile::index_t>& seqlen_qs,
                        const std::vector<ck_tile::index_t>& seqlen_ks,
                        int hdim,
                        bool perm,
                        float scale_s,
                        const std::string& mask_str,
                        std::string& selected_kernel,
                        bool lse = false)
{
    return fmha_fwd_run<DataTypeConfig>(mode,
                                        batch,
                                        nhead,
                                        nhead_k,
                                        seqlen_qs,
                                        seqlen_ks,
                                        hdim,
                                        hdim,
                                        0,       // seqlen_knew
                                        {-1},    // seqlen_qpads
                                        {-1},    // seqlen_kpads
                                        {},      // q_eff_lens_per_batch
                                        {},      // kv_eff_lens_per_batch
                                        0,       // rotary_dim
                                        perm,    // i_perm
                                        perm,    // o_perm
                                        scale_s, // scale_s
                                        0,       // logits_soft_cap
                                        true,    // is_v_rowmajor
                                        lse,
                                        0,     // page_block_size
                                        false, // use_cache_batch_idx
                                        "n",   // bias_str
                                        0.0f,  // p_drop
                                        0,     // drop_seed
                                        0,     // drop_offset
                                        false, // drop_prefs
                                        mask_str,
                                        qscale_str,
                                        true, // is_rotary_interleaved
                                        1,    // num_splits
                                        COMMON_ARGS,
                                        std::nullopt,
                                        &selected_kernel);
}

// qr_tdm_pingpong's persistent option (d64, group mode): a workgroup runs a chain of batches.
// Batches without query rows store nothing: O's rows of the heads are interleaved here
// (o_perm false), so a store of theirs would land on the next batch's rows.
class QrTdmPingPongPersistent : public TestWithParam<const char*>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QrTdmPingPongPersistent,
                         // the batch that differs from the others
                         Values("none", "no_rows_middle", "no_rows_last", "no_keys"));

TEST_P(QrTdmPingPongPersistent, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_pingpong is only supported on gfx1250";

        const std::string odd_batch = GetParam();
        // Chains of 32 batches on 4 workgroups a CU, a head each. The first chain's batches have
        // the most keys, so its last batch ends after the next chain's first one; so does a store
        // the kernel makes ahead of the chain, after a look at each of its batches, which a chain
        // of 16 is too short for. More CUs than the uneven runs below take, and few enough for
        // the reference.
        constexpr int num_cus = 128;
        constexpr int nhead   = 32;
        constexpr int chain   = 32;
        const ck_tile::ScopedFmhaFwdTestTopologyOverride topology(num_cus, 4);
        constexpr int batch = chain * (4 * num_cus / nhead);
        std::vector<ck_tile::index_t> seqlen_qs(batch, 128);
        std::vector<ck_tile::index_t> seqlen_ks(batch, 64);
        std::fill_n(seqlen_ks.begin(), chain, 160);
        const int odd = odd_batch == "no_rows_last" ? batch - 1 : chain - 1;
        if(odd_batch != "none")
            seqlen_ks[odd] = 0;
        if(odd_batch == "no_rows_middle" || odd_batch == "no_rows_last")
            seqlen_qs[odd] = 0;

        std::string selected_kernel;
        const auto result = RunMaskedFwd(mode_enum::group,
                                         batch,
                                         nhead,
                                         -1,
                                         seqlen_qs,
                                         seqlen_ks,
                                         64,
                                         false,
                                         0,
                                         "0",
                                         selected_kernel);
        ASSERT_EQ(result, fwd_result::success) << selected_kernel;
        EXPECT_NE(selected_kernel.find("_ps_qr_tdm_pingpong_"), std::string::npos)
            << selected_kernel;
    }
}

// The persistent option's uneven runs, which the host asks for on devices of up to 96 CUs only:
// batches from the most keys to the fewest, so runs of equal counts would be far from equal cost.
// A batch count the runs do not divide has no launch generations to weight.
class QrTdmPingPongPersistentUnevenRuns : public TestWithParam<std::tuple<int, bool>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QrTdmPingPongPersistentUnevenRuns,
                         // batches past a multiple of the runs, lse
                         Values(std::tuple{0, true}, std::tuple{5, false}));

TEST_P(QrTdmPingPongPersistentUnevenRuns, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_pingpong is only supported on gfx1250";

        const auto [more_batches, lse] = GetParam();
        // few CUs, so few batches for the reference
        constexpr int num_cus = 32;
        constexpr int nhead   = 4;
        const ck_tile::ScopedFmhaFwdTestTopologyOverride topology(num_cus, 1);
        const int batch = 8 * (4 * num_cus / nhead) + more_batches;
        std::vector<ck_tile::index_t> seqlen_qs(batch, 128);
        std::vector<ck_tile::index_t> seqlen_ks(batch);
        for(int i = 0; i < batch; ++i)
            seqlen_ks[i] = 1 + 320 * (batch - 1 - i) / batch;
        seqlen_qs[batch / 3] = 0;
        seqlen_ks[batch / 3] = 0;
        seqlen_ks[batch / 2] = 0;

        std::string selected_kernel;
        const auto result = RunMaskedFwd(mode_enum::group,
                                         batch,
                                         nhead,
                                         -1,
                                         seqlen_qs,
                                         seqlen_ks,
                                         64,
                                         false,
                                         0,
                                         "0",
                                         selected_kernel,
                                         lse);
        ASSERT_EQ(result, fwd_result::success) << selected_kernel;
        EXPECT_NE(selected_kernel.find("_ps_qr_tdm_pingpong_"), std::string::npos)
            << selected_kernel;
    }
}

// qr_tdm_pingpong's head-cluster option (d128, batch mode, masked GQA): the query heads of a KV
// head in clusters of 4, one or two clusters a KV head.
class QrTdmPingPongHeadCluster
    : public TestWithParam<std::tuple<std::tuple<int, int>, const char*, bool>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QrTdmPingPongHeadCluster,
                         // (query heads, KV heads), mask, BHSD (BSHD otherwise)
                         Combine(Values(std::tuple{32, 8}, std::tuple{16, 2}),
                                 Values("1", "2", "t:-1,20"),
                                 Bool()));

TEST_P(QrTdmPingPongHeadCluster, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_pingpong is only supported on gfx1250";
        if(ck_tile::get_max_cluster_size() < 4)
            GTEST_SKIP() << "The device launches no cluster of 4 workgroups";

        const auto [heads, mask_str, perm] = GetParam();
        const auto [nhead, nhead_k]        = heads;
        // four 128-row blocks a CU
        constexpr int seqlen = 1024;
        const int batch = ck_tile::integer_divide_ceil(4 * static_cast<int>(ck_tile::get_num_cus()),
                                                       nhead * seqlen / 128);

        std::string selected_kernel;
        const auto result = RunMaskedFwd(mode_enum::batch,
                                         batch,
                                         nhead,
                                         nhead_k,
                                         {seqlen},
                                         {seqlen},
                                         128,
                                         perm,
                                         0,
                                         mask_str,
                                         selected_kernel);
        ASSERT_EQ(result, fwd_result::success) << selected_kernel;
        EXPECT_NE(selected_kernel.find("_hc4_qr_tdm_pingpong_"), std::string::npos)
            << selected_kernel;
    }
}

// A score scale of 0 (an fp8 one may underflow with the descales) makes every score 0: attention is
// uniform over the unmasked keys, with masked scores and the -inf initial row max in the
// softmax.
class PingPongZeroScale : public TestWithParam<std::tuple<int, int, const char*>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         PingPongZeroScale,
                         // hdim, seqlen_q, mask: the 16-row tiles, and the 128-row tile's
                         // head-padded instances
                         Values(std::tuple{128, 1, "0"},
                                std::tuple{128, 16, "2"},
                                std::tuple{64, 1, "0"},
                                std::tuple{256, 1, "0"},
                                std::tuple{112, 256, "0"},
                                std::tuple{112, 256, "1"},
                                std::tuple{112, 256, "t:100,20"}));

TEST_P(PingPongZeroScale, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig,
                                    FmhaFwdFp16,
                                    FmhaFwdBf16,
                                    FmhaFwdFp8,
                                    FmhaFwdFp8Bf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm_pingpong is only supported on gfx1250";

        const auto [hdim, seqlen_q, mask_str] = GetParam();
        std::string selected_kernel;
        const auto result = RunMaskedFwd(mode_enum::batch,
                                         2,
                                         4,
                                         -1,
                                         {seqlen_q},
                                         {256},
                                         hdim,
                                         true,
                                         std::numeric_limits<float>::denorm_min(),
                                         mask_str,
                                         selected_kernel);
        CHECK_RESULT(result);
        EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;
    }
}

// Whether this build's instance list has the head dim's own instances (the test's CMake reads
// the generated sources).
inline bool BuildHasHeadDim(int hdim)
{
    switch(hdim)
    {
    case 96:
#ifdef CK_TILE_TEST_FMHA_HAS_D96
        return true;
#else
        return false;
#endif
    case 128:
#ifdef CK_TILE_TEST_FMHA_HAS_D128
        return true;
#else
        return false;
#endif
    case 160:
#ifdef CK_TILE_TEST_FMHA_HAS_D160
        return true;
#else
        return false;
#endif
    case 256:
#ifdef CK_TILE_TEST_FMHA_HAS_D256
        return true;
#else
        return false;
#endif
    case 512:
#ifdef CK_TILE_TEST_FMHA_HAS_D512
        return true;
#else
        return false;
#endif
    default: return true;
    }
}

// Whether the build has an instance for a 16-bit call at the head dim: an instance of that
// head dim, or a head-padded instance of the next head dim up that holds both head dims of
// the call (d128 for (96, 96), d256 for (160, 160)).
inline bool BuildRunsHeadDim(int hdim)
{
    switch(hdim)
    {
    case 96: return BuildHasHeadDim(96) || BuildHasHeadDim(128);
    case 160: return BuildHasHeadDim(160) || BuildHasHeadDim(256);
    default: return BuildHasHeadDim(hdim);
    }
}

// The cases (head dim first) this build has instances for: a suite registers no case at the
// other head dims.
template <typename Case>
std::vector<Case> CasesAtBuiltHeadDims(std::vector<Case> cases)
{
    cases.erase(std::remove_if(cases.begin(),
                               cases.end(),
                               [](const Case& c) { return !BuildRunsHeadDim(std::get<0>(c)); }),
                cases.end());
    return cases;
}

// gfx125x-only: qr_tdm_pingpong correctness at the head dims (160,160) and (96,96), which the
// generic General sweep does not request, with the pipeline asserted. Non-multiple seqlens
// select the seqlen-padded instances.
//
// These cases also lock the bm0 crossover of the d96 and d160 instances: seqlen_q below N=128
// must select the bm0=64 tile, and at/above N=128 the bm0=128 tile. seqlen_q=128 covers the
// boundary; 99/127 cover below it. Group mode's longest sequence has this seqlen, and the dispatch
// reads that one (max_seqlen_q), so both modes cross there. A build without the d96 or d160
// instances runs the case on a head-padded d128 or d256 instance, which has other tiles: there
// only the pipeline is asserted.
class QrTdmNewHeadDim
    : public TestWithParam<std::tuple<mode_enum, std::tuple<int, int, int, int, const char*>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QrTdmNewHeadDim);
INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QrTdmNewHeadDim,
    Combine(Values(mode_enum::batch, mode_enum::group),
            ValuesIn(CasesAtBuiltHeadDims(std::vector{
                std::tuple{160, 160, 127, 509, "0"},   // 160 dense, seqlen-padded, bm0=64
                std::tuple{160, 160, 128, 256, "0"},   // 160 at N=128: bm0=128
                std::tuple{160, 160, 99, 256, "1"},    // 160 causal, bm0=64
                std::tuple{96, 96, 127, 509, "0"},     // 96/96 dense, bm0=64
                std::tuple{96, 96, 128, 256, "0"},     // 96/96 at N=128: bm0=128
                std::tuple{96, 96, 99, 256, "1"}})))); // 96/96 causal, bm0=64

TEST_P(QrTdmNewHeadDim, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm is only supported on gfx1250";

        auto [mode, dims]                                   = GetParam();
        auto [hdim_q, hdim_v, seqlen_q, seqlen_k, mask_str] = dims;
        std::string selected_kernel;
        auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                                   2,
                                                   2,
                                                   2,
                                                   {adjust_seqlen(seqlen_q)},
                                                   {adjust_seqlen(seqlen_k)},
                                                   adjust_hdim(hdim_q),
                                                   adjust_hdim(hdim_v),
                                                   0,
                                                   {-1},
                                                   {-1},
                                                   {},
                                                   {},
                                                   0,
                                                   true,
                                                   true,
                                                   0,
                                                   0,
                                                   true,
                                                   false,
                                                   0,
                                                   false,
                                                   "n",
                                                   0.0f,
                                                   0,
                                                   0,
                                                   false,
                                                   mask_str,
                                                   qscale_str,
                                                   true,
                                                   1,
                                                   COMMON_ARGS,
                                                   std::nullopt,
                                                   &selected_kernel);
        ASSERT_EQ(result, fwd_result::success);
        EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;

        // bm0 crossover at max_seqlen_q == 128, which is seqlen_q in batch mode and the longest
        // sequence, of that length, in group mode. The tile is embedded in the kernel name as
        // "_b<bm0>x<bn0>x...".
        if(!BuildHasHeadDim(hdim_q))
            return;
        if(seqlen_q >= 128)
            EXPECT_NE(selected_kernel.find("_b128x"), std::string::npos) << selected_kernel;
        else
            EXPECT_NE(selected_kernel.find("_b64x"), std::string::npos) << selected_kernel;
    }
}

// gfx125x-only: qr_tdm at the large head dims whose LDS arena only fits a single
// unguarded bm0=64 tile with no bm0=128 fallback -- (256,256) and (512,512).
// General reaches 256 through HDimValues but never 512. Keeping 512 out of
// HDimValues is a deliberate cost choice rather than a hard constraint: AllLong crosses that list
// with dropout and bias tuples, qr_tdm emits no dropout instance and the qr fallback stops at head
// dim 256 (the hdim <= 256 gate in fmha_fwd.py), so the d512 rows would only ever CHECK_RESULT-skip
// -- paying full d512 codegen and build time to produce skips.
//
// Beyond the numerics these cases pin what the dispatcher hands out: the head dim's own
// qr_tdm_pingpong instance, bm0 64 at every seqlen_q (the crossover QrTdmNewHeadDim checks does not
// apply -- there is no second tile to cross to), and the mask and LSE variants the trait
// combination selects.
class QrTdmLargeHeadDim
    : public TestWithParam<
          std::tuple<mode_enum, std::tuple<int, int, int, const char*, const char*, bool, bool>>>
{
};

// hdim, seqlen_q, seqlen_k, mask, bias, lse, perm. Non-multiple seqlens select the
// seqlen-padded instances; seqlen_k > seqlen_q and seqlen_q > seqlen_k are both
// represented, as are top-left, bottom-right and a live sliding window.
//
// lse is a parameter rather than def_lse so that the causal rows run the simplified-
// mask causal specialisation (_mc, see get_pipelines in fmha_fwd.py) both with and
// without the LSE.
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QrTdmLargeHeadDim);
INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QrTdmLargeHeadDim,
    Combine(Values(mode_enum::batch, mode_enum::group),
            ValuesIn(CasesAtBuiltHeadDims(std::vector{
                std::tuple{512, 127, 509, "0", "n", true, false},        // padded seqlens, bshd
                std::tuple{512, 128, 256, "0", "n", false, true},        // tile-multiple seqlen_q
                std::tuple{512, 99, 256, "1", "n", false, true},         // causal top-left -> _mc
                std::tuple{512, 256, 256, "2", "n", false, true},        // causal bottom-r -> _mc
                std::tuple{512, 99, 256, "1", "n", true, true},          // causal with lse -> _mc
                std::tuple{512, 200, 520, "t:128,30", "n", false, true}, // window -> _mask
                std::tuple{512, 127, 509, "0", "e", true, true},         // elementwise bias
                std::tuple{512, 99, 256, "1", "a", false, true},         // alibi -> generic _mask
                std::tuple{512, 1, 509, "0", "n", true, false},          // the 16-row tile
                std::tuple{512, 16, 256, "2", "n", true, true},          // the 16-row tile, _mc
                std::tuple{256, 127, 509, "0", "n", true, false},
                std::tuple{256, 128, 256, "0", "n", false, true},
                std::tuple{256, 99, 256, "1", "n", false, true},
                std::tuple{256, 256, 256, "2", "n", false, true},
                std::tuple{256, 99, 256, "1", "n", true, true},
                std::tuple{256, 200, 520, "t:128,30", "n", false, true},
                std::tuple{256, 127, 509, "0", "e", true, true},
                std::tuple{256, 99, 256, "1", "a", false, true}}))));

TEST_P(QrTdmLargeHeadDim, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "qr_tdm is only supported on gfx1250";

        auto [mode, dims]                                              = GetParam();
        auto [hdim, seqlen_q, seqlen_k, mask_str, bias_str, lse, perm] = dims;

        const int adjusted_hdim = adjust_hdim(hdim);
        std::string selected_kernel;
        auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                                   2, // batch
                                                   2, // nhead
                                                   2, // nhead_k
                                                   {adjust_seqlen(seqlen_q)},
                                                   {adjust_seqlen(seqlen_k)},
                                                   adjusted_hdim,     // hdim_q
                                                   adjusted_hdim,     // hdim_v
                                                   0,                 // seqlen_knew
                                                   {-1},              // seqlen_qpads
                                                   {-1},              // seqlen_kpads
                                                   {},                // q_eff_lens_per_batch
                                                   {},                // kv_eff_lens_per_batch
                                                   0,                 // rotary_dim
                                                   perm,              // i_perm
                                                   perm,              // o_perm
                                                   0,                 // scale_s
                                                   0,                 // logits_soft_cap
                                                   def_is_v_rowmajor, // is_v_rowmajor
                                                   lse,               // lse
                                                   0,                 // page_block_size
                                                   false,             // use_cache_batch_idx
                                                   bias_str,          // bias_str
                                                   0.0f,              // p_drop
                                                   0,                 // drop_seed
                                                   0,                 // drop_offset
                                                   false,             // drop_prefs
                                                   mask_str,          // mask_str
                                                   qscale_str,
                                                   true, // is_rotary_interleaved
                                                   1,    // num_splits
                                                   COMMON_ARGS,
                                                   std::nullopt,
                                                   &selected_kernel);
        ASSERT_EQ(result, fwd_result::success)
            << "no instance for d" << adjusted_hdim << "; check that --optdim in "
            << "example/ck_tile/01_fmha/CMakeLists.txt still lists this head dim";

        // d256/d512 run qr_tdm_pingpong on every call here (no skip, head dims whole
        // multiples of its 8-element vectors).
        EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_"), std::string::npos) << selected_kernel;
        EXPECT_NE(selected_kernel.find("_d" + std::to_string(adjusted_hdim) + "_"),
                  std::string::npos)
            << selected_kernel;
        // The 16-row tile takes up to 16 query rows, and the 64-row one every longer query, in
        // batch and in group mode, unlike the head dims QrTdmNewHeadDim covers.
        EXPECT_NE(selected_kernel.find(seqlen_q <= 16 ? "_b16x" : "_b64x"), std::string::npos)
            << selected_kernel;

        // Mask variant: no mask stays _nmask_; causal takes the _mc specialisation
        // unless a bias forces the generic path (qr_tdm_pingpong's _mc also stores the
        // LSE, see get_pipelines in fmha_fwd.py); windows fall back to generic _mask.
        const bool is_causal      = mask_str == std::string("1") || mask_str == std::string("2");
        const char* expected_mask = mask_str == std::string("0")                  ? "_nmask_"
                                    : (is_causal && bias_str == std::string("n")) ? "_mc_"
                                                                                  : "_mask_";
        EXPECT_NE(selected_kernel.find(expected_mask), std::string::npos)
            << "expected " << expected_mask << " in " << selected_kernel;
        EXPECT_NE(selected_kernel.find(lse ? "_lse_" : "_nlse_"), std::string::npos)
            << selected_kernel;
    }
    else
    {
        GTEST_SKIP() << "qr_tdm_pingpong large head dims (256/512) are fp16/bf16 only";
    }
}

class General
    : public TestWithParam<std::tuple<std::tuple<int, int>,
                                      bool,
                                      bool,
                                      mode_enum,
                                      std::tuple<int, int, int, int, int, int, std::string>>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         General,
                         Combine(HDimValues,
                                 Bool(),
                                 IsVRowmajorValues,
                                 ModeValues,
                                 Values(std::tuple{2, 2, 1, 55, 256, -1, "0"},
                                        std::tuple{1, 3, -1, 100, 51, -1, "0"},
                                        std::tuple{2, 1, -1, 99, 256, -1, "1"},
                                        std::tuple{1, 2, 1, 1024, 256, -1, "2"},
                                        std::tuple{2, 1, -1, 3, 99, -1, "2"},
                                        std::tuple{1, 2, 1, 33, 0, -1, "2"},
                                        std::tuple{1, 2, 1, 1, 10, 32, "2"},
                                        std::tuple{1, 2, 1, 64, 1024, -1, "0"})));

TEST_P(General, DataTypeConfig)
{
    auto [hdims, perm, is_v_rowmajor, mode, dims_mask]                      = GetParam();
    auto [hdim_q, hdim_v]                                                   = hdims;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, seqlen_kpad, mask_str] = dims_mask;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,             // seqlen_knew
                                               {-1},          // seqlen_qpads
                                               {seqlen_kpad}, // seqlen_kpads
                                               {},            // q_eff_lens_per_batch
                                               {},            // kv_eff_lens_per_batch
                                               0,             // rotary_dim
                                               perm,          // i_perm
                                               perm,          // o_perm
                                               0,             // scale_s
                                               0,             // logits_soft_cap
                                               is_v_rowmajor, // is_v_rowmajor
                                               def_lse,       // lse
                                               0,             // page_block_size
                                               false,         // use_cache_batch_idx
                                               "n",           // bias_str
                                               0.0f,          // p_drop
                                               0,             // drop_seed
                                               0,             // drop_offset
                                               false,         // drop_prefs
                                               mask_str,      // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

// Max logits next to the LSE (fmha_fwd_args::max_logits_ptr). The long rows span several K
// tiles; s_k=0 leaves rows with no visible key (-inf).
class MaxLogits : public TestWithParam<std::tuple<std::tuple<int, int>,
                                                  mode_enum,
                                                  std::tuple<int, int, int, int, int, std::string>>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         MaxLogits,
                         Combine(HDimValues,
                                 ModeValues,
                                 Values(std::tuple{2, 2, 1, 1000, 1037, "0"},
                                        std::tuple{2, 2, 1, 1000, 1037, "1"},
                                        std::tuple{2, 2, 1, 1000, 1037, "2"},
                                        std::tuple{2, 4, -1, 16, 1024, "0"},
                                        std::tuple{2, 4, -1, 1024, 1024, "t:128,0"},
                                        std::tuple{1, 2, 1, 33, 0, "2"},
                                        std::tuple{2, 4, -1, 16, 0, "0"},
                                        std::tuple{2, 16, -1, 1024, 1024, "1"},
                                        std::tuple{2, 16, -1, 16, 1024, "2"})));

TEST_P(MaxLogits, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        auto [hdims, mode, dims_mask]                              = GetParam();
        auto [hdim_q, hdim_v]                                      = hdims;
        auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

        std::string selected_kernel;
        auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                                   batch,
                                                   nhead,
                                                   nhead_k,
                                                   {adjust_seqlen(seqlen_q)},
                                                   {adjust_seqlen(seqlen_k)},
                                                   hdim_q,
                                                   hdim_v,
                                                   0,     // seqlen_knew
                                                   {-1},  // seqlen_qpads
                                                   {-1},  // seqlen_kpads
                                                   {},    // q_eff_lens_per_batch
                                                   {},    // kv_eff_lens_per_batch
                                                   0,     // rotary_dim
                                                   true,  // i_perm
                                                   true,  // o_perm
                                                   0,     // scale_s
                                                   0,     // logits_soft_cap
                                                   true,  // is_v_rowmajor
                                                   true,  // lse
                                                   0,     // page_block_size
                                                   false, // use_cache_batch_idx
                                                   "n",   // bias_str
                                                   0.0f,  // p_drop
                                                   0,     // drop_seed
                                                   0,     // drop_offset
                                                   false, // drop_prefs
                                                   mask_str,
                                                   qscale_str,
                                                   true, // is_rotary_interleaved
                                                   1,    // num_splits
                                                   COMMON_ARGS,
                                                   std::nullopt,
                                                   &selected_kernel,
                                                   true); // store_max_logits
        CHECK_RESULT(result);
        EXPECT_NE(selected_kernel.find("_maxl"), std::string::npos) << selected_kernel;
    }
    else
    {
        GTEST_SKIP() << "max logits: fp16/bf16 only";
    }
}

// Every other suite pins the scale to TestConfigs<T>::qscale_str, leaving the rest untested.
// Only gfx125x has more than one, so the sweep is compiled in there alone.
#ifdef CK_TILE_TEST_FMHA_QSCALE_SWEEP
enum class sink_kind
{
    none,
    gptoss,
    streamllm
};

// Full causal (left=-1) makes y == y_total, so x_start is 0 and the sink phase collapses.
// This row checks that the has_sink instantiation matches the sinkless answer; the live
// sink phase is carried by the local-window tuples below instead.
constexpr auto kStreamLlmMask = "b:-1,0,2";

constexpr bool kIsMxFp8Config =
    ck_tile::is_any_of<DataTypeConfig, FmhaFwdMxFp8, FmhaFwdMxFp8Bf16>::value;
constexpr bool kIsFp8Config = ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp8, FmhaFwdFp8Bf16>::value;

#ifdef CK_TILE_TEST_FMHA_NO_LSE
static auto FwdLseValues = ValuesIn(std::vector<bool>{false});
#else
static auto FwdLseValues = ValuesIn(std::vector<bool>{false, true});
#endif
#ifdef CK_TILE_TEST_FMHA_NO_FP8_BIAS
constexpr bool kHasFp8Bias = false;
#else
constexpr bool kHasFp8Bias = true;
#endif

// On gfx125x the FP8 suites below must reach qr_tdm_fp8_sched or qr_tdm_pingpong, not fall
// back to the generic pipeline. Which of the two takes a call follows its bias, head dim
// padding, sink logit and grid (the codegen tests cover that choice).
bool ExpectsFp8Tdm(bool is_v_rowmajor)
{
    return ck_tile::is_gfx125_supported() && (kIsFp8Config || (kIsMxFp8Config && is_v_rowmajor));
}

bool IsFp8TdmKernel(const std::string& kernel_name)
{
    return kernel_name.find("_qr_tdm_fp8_sched_") != std::string::npos ||
           kernel_name.find("_qr_tdm_pingpong_") != std::string::npos;
}

void ExpectFp8Tdm(const std::string& kernel_name, bool is_v_rowmajor)
{
    if(ExpectsFp8Tdm(is_v_rowmajor))
        EXPECT_TRUE(IsFp8TdmKernel(kernel_name)) << kernel_name;
}

// Head dims qr_tdm_fp8_sched does not cover (IsFp8QrTdmHdim) run on qr_tdm or qr_tdm_pingpong.
void ExpectFp8QrTdm(const std::string& kernel_name, bool is_v_rowmajor)
{
    if(ExpectsFp8Tdm(is_v_rowmajor))
    {
        EXPECT_NE(kernel_name.find("_qr_tdm_"), std::string::npos) << kernel_name;
        EXPECT_EQ(kernel_name.find("qr_tdm_fp8_sched"), std::string::npos) << kernel_name;
    }
}

// Unlike CHECK_RESULT, a missing instance fails wherever a TDM kernel is expected.
#define CHECK_FP8_TDM_RESULT(result, is_v_rowmajor)                           \
    do                                                                        \
    {                                                                         \
        if(result == fwd_result::no_instance && ExpectsFp8Tdm(is_v_rowmajor)) \
            FAIL() << "No TDM instance for current parameters";               \
        CHECK_RESULT(result);                                                 \
    } while(0)

// The same for the head dims of ExpectFp8QrTdm.
#define CHECK_FP8_QR_TDM_RESULT(result, is_v_rowmajor)                        \
    do                                                                        \
    {                                                                         \
        if(result == fwd_result::no_instance && ExpectsFp8Tdm(is_v_rowmajor)) \
            FAIL() << "No qr_tdm instance for current parameters";            \
        CHECK_RESULT(result);                                                 \
    } while(0)

// Whether this build's instance list has the FP8 scale kind at the head dim: a build may hold
// the per-head and block descales at some head dims only (the test's CMake reads the head dims from
// the generated sources). An instance serves the head dims above the next smaller one of 64, 128,
// 192, 256 and 512 up to its own.
inline bool BuildHasFp8Scale(std::string_view qscale, int hdim)
{
#ifdef CK_TILE_TEST_FMHA_FP8_PERHEAD_HDIMS
    constexpr int per_head[]    = {0, CK_TILE_TEST_FMHA_FP8_PERHEAD_HDIMS};
    constexpr int block_scale[] = {0, CK_TILE_TEST_FMHA_FP8_BLOCKSCALE_HDIMS};
    if(qscale == "ph" || qscale == "bs")
    {
        const int top     = hdim <= 64    ? 64
                            : hdim <= 128 ? 128
                            : hdim <= 192 ? 192
                            : hdim <= 256 ? 256
                                          : 512;
        const auto serves = [=](int built) { return hdim <= built && built <= top; };
        return qscale == "ph" ? std::any_of(std::begin(per_head), std::end(per_head), serves)
                              : std::any_of(std::begin(block_scale), std::end(block_scale), serves);
    }
#endif
    ck_tile::ignore = qscale;
    ck_tile::ignore = hdim;
    return true;
}

// CHECK_FP8_TDM_RESULT for a test that runs other head dims than d128: a scale kind this
// build has no instance of at the head dim skips.
#define CHECK_FP8_TDM_RESULT_AT(result, is_v_rowmajor, qscale, hdim)                    \
    do                                                                                  \
    {                                                                                   \
        if(result == fwd_result::no_instance && !BuildHasFp8Scale(qscale, hdim))        \
            GTEST_SKIP() << "This build has no instance of this scale at the head dim"; \
        CHECK_FP8_TDM_RESULT(result, is_v_rowmajor);                                    \
    } while(0)

// FP8 head dims qr_tdm_fp8_sched does not cover: qr_tdm, or a wider bucket's padded
// qr_tdm_pingpong instance where the build has no bucket of that head dim.
bool IsFp8QrTdmHdim(int hdim) { return hdim == 32 || hdim == 96 || hdim == 160 || hdim == 512; }

void ExpectFp8Pipeline(int hdim, const std::string& kernel_name, bool is_v_rowmajor)
{
    if(IsFp8QrTdmHdim(hdim))
        ExpectFp8QrTdm(kernel_name, is_v_rowmajor);
    else
        ExpectFp8Tdm(kernel_name, is_v_rowmajor);
}

// CHECK_FP8_TDM_RESULT_AT and ExpectFp8Tdm, or the qr_tdm forms, by head dim.
#define CHECK_FP8_PIPELINE(result, kernel_name, hdim, is_v_rowmajor, qscale) \
    do                                                                       \
    {                                                                        \
        if(IsFp8QrTdmHdim(hdim))                                             \
            CHECK_FP8_QR_TDM_RESULT(result, is_v_rowmajor);                  \
        else                                                                 \
            CHECK_FP8_TDM_RESULT_AT(result, is_v_rowmajor, qscale, hdim);    \
        ExpectFp8Pipeline(hdim, kernel_name, is_v_rowmajor);                 \
    } while(0)

// Skip unsupported MX features and FP8 bias omitted by this build.
#define SKIP_IF_FP8_UNSUPPORTED(is_v_rowmajor, bias_str)                         \
    do                                                                           \
    {                                                                            \
        if(kIsFp8Config && !kHasFp8Bias && std::string_view(bias_str) != "n")    \
            GTEST_SKIP() << "This build excludes FP8 bias instances";            \
        if(kIsMxFp8Config && std::string_view(bias_str) != "n")                  \
            GTEST_SKIP() << "MX has no elementwise bias";                        \
        if(kIsMxFp8Config && !(is_v_rowmajor) && ck_tile::is_gfx125_supported()) \
            GTEST_SKIP() << "gfx125x MX runs on row-major V only";               \
    } while(0)

// Head dims built (test/ck_tile/fmha/CMakeLists.txt); a head dim without its own instances skips.
// The leading 0 keeps the array non-empty when nothing is built.
#ifdef CK_TILE_TEST_FMHA_BUILT_HDIMS
constexpr int kBuiltHdims[] = {0, CK_TILE_TEST_FMHA_BUILT_HDIMS};
constexpr bool IsHdimBuilt(int hdim)
{
    for(int built : kBuiltHdims)
        if(built == hdim)
            return true;
    return false;
}
#else
constexpr bool IsHdimBuilt(int) { return true; }
#endif
#define SKIP_IF_HDIM_NOT_BUILT(hdim)                                  \
    do                                                                \
    {                                                                 \
        if(!IsHdimBuilt(hdim))                                        \
            GTEST_SKIP() << "Head dim " << (hdim) << " is not built"; \
    } while(0)

class QuantScale
    : public TestWithParam<std::tuple<mode_enum,
                                      const char*,
                                      sink_kind,
                                      std::tuple<int, int, int, int, int, std::string>>>
{
};

// hdim 128 is where perhead and blockscale exist. The non-multiple seqlens select the
// seqlen-padded instances; the last tuple is a tile multiple so the unpadded pack-GQA path
// is covered too. This sweep pins bias to "n"; fp8 bias + sink is carried by SinkWindowMask.
INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScale,
    Combine(ModeValues,
            QScaleValues,
            Values(sink_kind::none, sink_kind::gptoss, sink_kind::streamllm),
            Values(std::tuple{2, 2, 1, 55, 256, "0"},   // GQA, seqlen_q << seqlen_k
                   std::tuple{1, 3, -1, 100, 51, "0"},  // plain MHA, seqlen_q > seqlen_k
                   std::tuple{2, 1, -1, 99, 256, "1"},  // causal
                   std::tuple{1, 2, 1, 1024, 256, "2"}, // GQA, causal bottom-right
                   std::tuple{1, 4, 2, 256, 256, "0"},  // Pack-GQA: ratio 2, no mask, s%128==0
                   // The two local-window tuples below are the only non-empty sink phases
                   // here; causal masks collapse it, and only then does the descale index
                   // leave k_origin. sink=128 == kN0 is the prologue jump.
                   std::tuple{1, 2, 1, 1024, 1024, "t:128,30,128"},
                   // sink=512 gives num_sink_loop 4, reaching the mainloop jump that
                   // sink <= kN0 never does; GQA ratio 2 crosses it with the descale stride.
                   std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512"})));

// init=3 fills Q/K/V up to the fp8 maximum, which only stands for a real tensor when a
// descale maps that maximum back to qkv_max. Without a descale the values stay at the fp8
// scale, the logits reach ~3e5 in the exp2 domain and the softmax collapses to an argmax.
// There half an fp32 ulp of the row max is worth 1% of the exponential, and the fp8 P
// operand snaps that factor out of the numerator while the row sum keeps it, so the whole
// row lands 1% off. Anchor the no-scale inputs on qkv_max, as the three descales do.
const char* qscale_init_method(std::string_view qscale)
{
    return qscale == "n" ? "0" : init_method;
}

TEST_P(QuantScale, DataTypeConfig)
{
    auto [mode, qscale, sink, dims_mask]                       = GetParam();
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

    const std::string mask = sink == sink_kind::streamllm ? kStreamLlmMask : mask_str;
    const int init_sink    = sink == sink_kind::gptoss ? 1 : 0;

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(128),
        adjust_hdim(128),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        def_is_v_rowmajor,
        def_lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,         // do_validation
        init_sink, // init_sink_value
        1,         // pack_gqa
        stream_config);
    CHECK_RESULT(result);
}

// Elementwise bias across the quantization scales, with the sink logit and sink tokens.
class QuantScaleBias : public QuantScale
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleBias,
    Combine(ModeValues,
            QScaleValues,
            // streamllm swaps in kStreamLlmMask; the t:128,30 rows carry the live sink tokens.
            Values(sink_kind::none, sink_kind::gptoss, sink_kind::streamllm),
            Values(std::tuple{2, 2, 1, 55, 256, "0"},   // GQA, seqlen_q << seqlen_k
                   std::tuple{1, 3, -1, 300, 129, "0"}, // query/key tails
                   std::tuple{2, 1, -1, 256, 256, "1"}, // causal
                   std::tuple{1, 4, 2, 256, 256, "0"},  // GQA ratio 2 (bias turns Pack-GQA off)
                   std::tuple{1, 2, 1, 1024, 1024, "t:128,30,128"},
                   // num_sink_loop 4: the bias window jumps from the sink tokens mid-loop
                   std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512"})));

TEST_P(QuantScaleBias, DataTypeConfig)
{
    auto [mode, qscale, sink, dims_mask]                       = GetParam();
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

    const std::string mask = sink == sink_kind::streamllm ? kStreamLlmMask : mask_str;
    const int init_sink    = sink == sink_kind::gptoss ? 1 : 0;
    SKIP_IF_FP8_UNSUPPORTED(def_is_v_rowmajor, "e");

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(128),
        adjust_hdim(128),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        def_is_v_rowmajor,
        def_lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "e",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,         // do_validation
        init_sink, // init_sink_value
        1,         // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    CHECK_FP8_TDM_RESULT(result, def_is_v_rowmajor);
    ExpectFp8Tdm(kernel_name, def_is_v_rowmajor);
}

// LSE across every quantization scale; MXFP8 adds row-major V, the layout gfx125x MX runs on.
class QuantScaleLse
    : public TestWithParam<
          std::tuple<mode_enum, const char*, bool, std::tuple<int, int, int, int, int>>>
{
};

static auto LseVRowmajorValues =
    ValuesIn(std::is_same_v<DataTypeConfig, FmhaFwdMxFp8> ? std::vector<bool>{false, true}
                                                          : std::vector<bool>{def_is_v_rowmajor});

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleLse,
                         Combine(ModeValues,
                                 QScaleValues,
                                 LseVRowmajorValues,
                                 Values(std::tuple{2, 2, 1, 55, 256},       // GQA, short query
                                        std::tuple{1, 3, -1, 100, 51},      // seqlen_q > seqlen_k
                                        std::tuple{1, 4, 2, 256, 256},      // tile multiple
                                        std::tuple{2, 2, -1, 300, 1000}))); // query/key tails

TEST_P(QuantScaleLse, DataTypeConfig)
{
    auto [mode, qscale, is_v_rowmajor, dims]         = GetParam();
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k] = dims;
    SKIP_IF_FP8_UNSUPPORTED(is_v_rowmajor, "n");

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(128),
        adjust_hdim(128),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        is_v_rowmajor,
        true,  // lse
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        "0",   // mask_str
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        0, // init_sink_value
        1, // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
#ifdef CK_TILE_TEST_FMHA_NO_LSE
    EXPECT_EQ(result, fwd_result::no_instance);
#else
    CHECK_FP8_TDM_RESULT(result, is_v_rowmajor);
    ExpectFp8Tdm(kernel_name, is_v_rowmajor);
#endif
}

// Causal and sliding-window masks across every quantization scale, with and without LSE.
class QuantScaleMask
    : public TestWithParam<std::tuple<mode_enum,
                                      const char*,
                                      bool,
                                      bool,
                                      std::tuple<int, int, int, int, int, std::string>>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleMask,
    Combine(ModeValues,
            QScaleValues,
            FwdLseValues, // lse
            LseVRowmajorValues,
            Values(std::tuple{1, 2, 1, 300, 1000, "t"},       // causal top-left, key tail
                   std::tuple{2, 2, -1, 1000, 300, "b"},      // causal bottom-right, empty rows
                   std::tuple{1, 2, 1, 256, 256, "t:128,30"}, // sliding window, tile multiple
                   std::tuple{1, 3, -1, 500, 700, "b:128,30"},
                   std::tuple{2, 2, 1, 129, 161, "b:-1,64"})));

TEST_P(QuantScaleMask, DataTypeConfig)
{
    auto [mode, qscale, lse, is_v_rowmajor, dims_mask]         = GetParam();
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;
    SKIP_IF_FP8_UNSUPPORTED(is_v_rowmajor, "n");

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(128),
        adjust_hdim(128),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        is_v_rowmajor,
        lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        0, // init_sink_value
        1, // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    CHECK_FP8_TDM_RESULT(result, is_v_rowmajor);
    ExpectFp8Tdm(kernel_name, is_v_rowmajor);
}

// Variable-length groups with physical Q/K padding; the runner drops K padding for MX types.
class QuantScaleGroupPad
    : public TestWithParam<
          std::tuple<std::tuple<int, int>, const char*, bool, std::string, std::tuple<int, int>>>
{
};

// Every head dim of the scheduled FP8 pipeline; other data types keep head dim 128.
static const auto kGroupPadHdims =
    kIsMxFp8Config || kIsFp8Config
        ? std::vector<std::tuple<int, int>>{{64, 64}, {128, 128}, {192, 128}, {256, 256}}
        : std::vector<std::tuple<int, int>>{{128, 128}};

// FP8 head dims that run on qr_tdm (IsFp8QrTdmHdim).
static const auto kQrTdmHdims =
    kIsMxFp8Config || kIsFp8Config
        ? std::vector<std::tuple<int, int>>{{32, 32}, {96, 96}, {160, 160}, {512, 512}}
        : std::vector<std::tuple<int, int>>{};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleGroupPad,
                         Combine(ValuesIn(kGroupPadHdims),
                                 QScaleValues,
                                 FwdLseValues, // lse
                                 Values("0", "t", "b:128,30"),
                                 Values(std::tuple{2, 1}, std::tuple{4, 2})));
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwdQrTdm,
                         QuantScaleGroupPad,
                         Combine(ValuesIn(kQrTdmHdims),
                                 QScaleValues,
                                 FwdLseValues, // lse
                                 Values("0", "t", "b:128,30"),
                                 Values(std::tuple{2, 1}, std::tuple{4, 2})));

TEST_P(QuantScaleGroupPad, DataTypeConfig)
{
    auto [hdims, qscale, lse, mask_str, heads] = GetParam();
    auto [hdim, hdim_v]                        = hdims;
    auto [nhead, nhead_k]                      = heads;
    SKIP_IF_HDIM_NOT_BUILT(hdim);

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::group,
        3, // batch
        nhead,
        nhead_k,
        {100, 300, 129},
        {161, 600, 129},
        adjust_hdim(hdim),
        adjust_hdim(hdim_v),
        0,               // seqlen_knew
        {128, 384, 256}, // seqlen_qpads
        {256, 640, 256}, // seqlen_kpads
        {},              // q_eff_lens_per_batch
        {},              // kv_eff_lens_per_batch
        0,               // rotary_dim
        true,            // i_perm
        true,            // o_perm
        0,               // scale_s
        0,               // logits_soft_cap
        true,            // is_v_rowmajor
        lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        0, // init_sink_value
        1, // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    CHECK_FP8_PIPELINE(result, kernel_name, hdim, true, qscale);
}

// Per-head sink logit (init_sink) and mask sink tokens across every quantization scale and LSE.
class QuantScaleSink
    : public TestWithParam<std::tuple<mode_enum,
                                      const char*,
                                      bool,
                                      bool,
                                      std::tuple<int, int, int, int, int, std::string, int>>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleSink,
    Combine(ModeValues,
            QScaleValues,
            FwdLseValues, // lse
            LseVRowmajorValues,
            Values(std::tuple{2, 2, 1, 300, 1000, "0", 1},  // sink logit, GQA, key tail
                   std::tuple{1, 3, -1, 1000, 256, "0", 1}, // sink logit, seqlen_q > seqlen_k
                   std::tuple{1, 4, 2, 256, 256, "0", 1},   // sink logit, tile multiple
                   std::tuple{2, 2, -1, 1000, 300, "b", 1}, // sink logit, empty rows
                   // gpt-oss: sliding window plus sink logit, GQA ratio 4
                   std::tuple{2, 4, 1, 1024, 1024, "t:127,0", 1},
                   std::tuple{1, 2, -1, 700, 1300, "b:128,0", 1},
                   // StreamingLLM sink tokens: prologue jump, num_sink_loop 4, key tail
                   std::tuple{1, 2, 1, 1024, 1024, "t:128,30,128", 0},
                   std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512", 1},
                   std::tuple{1, 2, -1, 1000, 1300, "b:128,30,200", 1})));

TEST_P(QuantScaleSink, DataTypeConfig)
{
    auto [mode, qscale, lse, is_v_rowmajor, dims_mask]                    = GetParam();
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str, init_sink] = dims_mask;
    SKIP_IF_FP8_UNSUPPORTED(is_v_rowmajor, "n");

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(128),
        adjust_hdim(128),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        is_v_rowmajor,
        lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,         // do_validation
        init_sink, // init_sink_value
        1,         // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    CHECK_FP8_TDM_RESULT(result, is_v_rowmajor);
    ExpectFp8Tdm(kernel_name, is_v_rowmajor);
}

// Head dim 64 across every quantization scale: masks, sink logit and tokens, bias, LSE.
using QuantScaleHdimParam =
    std::tuple<mode_enum,
               const char*,
               bool,
               std::tuple<int, int, int, int, int, std::string, std::string, int>>;

class QuantScaleHdim64 : public TestWithParam<QuantScaleHdimParam>
{
};

void RunQuantScaleHdim(int hdim,
                       const QuantScaleHdimParam& param,
                       int hdim_v  = -1,
                       bool qr_tdm = false)
{
    auto [mode, qscale, lse, dims]                                                  = param;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str, bias_str, init_sink] = dims;
    // gfx125x MXFP8 runs on row-major V.
    const bool is_v_rowmajor = kIsMxFp8Config || def_is_v_rowmajor;
    SKIP_IF_FP8_UNSUPPORTED(is_v_rowmajor, bias_str);
    SKIP_IF_HDIM_NOT_BUILT(hdim);

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(hdim),
        adjust_hdim(hdim_v < 0 ? hdim : hdim_v),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        is_v_rowmajor,
        lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        bias_str,
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,         // do_validation
        init_sink, // init_sink_value
        1,         // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    if(qr_tdm)
    {
        CHECK_FP8_QR_TDM_RESULT(result, is_v_rowmajor);
        ExpectFp8QrTdm(kernel_name, is_v_rowmajor);
        return;
    }
    CHECK_FP8_TDM_RESULT_AT(result, is_v_rowmajor, qscale, hdim);
    ExpectFp8Tdm(kernel_name, is_v_rowmajor);
}

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleHdim64,
    Combine(ModeValues,
            QScaleValues,
            FwdLseValues,                                                   // lse
            Values(std::tuple{2, 2, 1, 55, 256, "0", "n", 0},               // GQA, short query
                   std::tuple{1, 3, -1, 300, 129, "0", "n", 0},             // query/key tails
                   std::tuple{2, 1, -1, 256, 256, "1", "n", 0},             // causal
                   std::tuple{1, 2, 1, 256, 700, "t:128,30", "n", 0},       // sliding window
                   std::tuple{2, 4, 1, 1024, 1024, "t:127,0", "n", 1},      // gpt-oss
                   std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512", "n", 1}, // sink tokens
                   std::tuple{1, 2, -1, 1000, 300, "b", "n", 1}, // sink logit, empty rows
                   std::tuple{2, 2, 1, 300, 1000, "0", "e", 0},  // elementwise bias
                   std::tuple{1, 2, -1, 256, 700, "t", "e", 1},  // bias, mask and sink logit
                   std::tuple{1, 2, 1, 300, 1000, "0", "n", 1},  // sink logit without a mask
                   std::tuple{1, 3, -1, 300, 129, "0", "e", 1},  // bias and sink logit, no mask
                   std::tuple{1, 3, -1, 500, 700, "b:128,30", "e", 0}, // bias, window past key 0
                   std::tuple{1, 2, 1, 256, 1000, "b:128,30,200", "e", 1}, // bias, sink tokens
                   std::tuple{1, 2, -1, 300, 512, "0", "n", 0})));         // MHA, key tile multiple

TEST_P(QuantScaleHdim64, DataTypeConfig) { RunQuantScaleHdim(64, GetParam()); }

// Head dim 256 (one workgroup per CU on gfx125x) with the same rows as head dim 64.
class QuantScaleHdim256 : public TestWithParam<QuantScaleHdimParam>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleHdim256,
    Combine(ModeValues,
            QScaleValues,
            FwdLseValues,                                                   // lse
            Values(std::tuple{2, 2, 1, 55, 256, "0", "n", 0},               // GQA, short query
                   std::tuple{1, 3, -1, 300, 129, "0", "n", 0},             // query/key tails
                   std::tuple{2, 1, -1, 256, 256, "1", "n", 0},             // causal
                   std::tuple{1, 2, 1, 256, 700, "t:128,30", "n", 0},       // sliding window
                   std::tuple{2, 4, 1, 1024, 1024, "t:127,0", "n", 1},      // gpt-oss
                   std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512", "n", 1}, // sink tokens
                   std::tuple{1, 2, -1, 1000, 300, "b", "n", 1}, // sink logit, empty rows
                   std::tuple{2, 2, 1, 300, 1000, "0", "e", 0},  // elementwise bias
                   std::tuple{1, 2, -1, 256, 700, "t", "e", 1},  // bias, mask and sink logit
                   std::tuple{1, 2, 1, 300, 1000, "0", "n", 1},  // sink logit without a mask
                   std::tuple{1, 3, -1, 300, 129, "0", "e", 1},  // bias and sink logit, no mask
                   std::tuple{1, 3, -1, 500, 700, "b:128,30", "e", 0}, // bias, window past key 0
                   std::tuple{1, 2, 1, 256, 1000, "b:128,30,200", "e", 1}, // bias, sink tokens
                   std::tuple{1, 2, -1, 300, 512, "0", "n", 0})));         // MHA, key tile multiple

TEST_P(QuantScaleHdim256, DataTypeConfig) { RunQuantScaleHdim(256, GetParam()); }

// Head dims qr_tdm_fp8_sched does not cover (32 / 96 / 160 stored as 64 / 128 / 192, and 512) run
// on qr_tdm, with the rows of head dim 64.
class QuantScaleQrTdmHdim : public TestWithParam<std::tuple<int, QuantScaleHdimParam>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleQrTdmHdim,
    Combine(Values(32, 96, 160, 512),
            Combine(ModeValues,
                    QScaleValues,
                    FwdLseValues,                                              // lse
                    Values(std::tuple{2, 2, 1, 55, 256, "0", "n", 0},          // GQA, short query
                           std::tuple{1, 3, -1, 300, 129, "0", "n", 0},        // query/key tails
                           std::tuple{2, 1, -1, 256, 256, "1", "n", 0},        // causal
                           std::tuple{1, 2, 1, 256, 700, "t:128,30", "n", 0},  // sliding window
                           std::tuple{2, 4, 1, 1024, 1024, "t:127,0", "n", 1}, // gpt-oss
                           std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512", "n", 1}, // sink tokens
                           std::tuple{1, 2, -1, 1000, 300, "b", "n", 1}, // sink logit, empty rows
                           std::tuple{2, 2, 1, 300, 1000, "0", "e", 0},  // elementwise bias
                           std::tuple{1, 2, -1, 256, 700, "t", "e", 1}, // bias, mask and sink logit
                           std::tuple{1, 2, 1, 300, 1000, "0", "n", 1}, // sink logit without a mask
                           std::tuple{1, 3, -1, 300, 129, "0", "e", 1}, // bias and sink logit
                           std::tuple{1, 3, -1, 500, 700, "b:128,30", "e", 0},     // bias, window
                           std::tuple{1, 2, 1, 256, 1000, "b:128,30,200", "e", 1}, // sink tokens
                           std::tuple{1, 2, -1, 300, 512, "0", "n", 0},            // MHA
                           std::tuple{1, 2, 1, 300, 100, "0", "n", 0}, // one partial KV tile
                           std::tuple{1, 2, 1, 300, 128, "0", "n", 0}, // one full KV tile
                           std::tuple{2, 4, 1, 1024, 1024, "t:128,30,64", "n", 1}, // one sink tile
                           std::tuple{2, 8, 2, 1, 1024, "0", "n", 0}))));          // decode, GQA

TEST_P(QuantScaleQrTdmHdim, DataTypeConfig)
{
    const auto& [hdim, param] = GetParam();
    RunQuantScaleHdim(hdim, param, -1, true);
}

// Decode-length queries in batch mode on every head dim, GQA and MHA.
class QuantScaleShortQuery
    : public TestWithParam<
          std::tuple<int,
                     const char*,
                     bool,
                     std::tuple<int, int, int, int, int, std::string, std::string, int>>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleShortQuery,
    Combine(Values(64, 128, 256),
            QScaleValues,
            FwdLseValues,                                                  // lse
            Values(std::tuple{2, 8, 2, 1, 1024, "0", "n", 0},              // GQA 4, Pack-GQA n/pt
                   std::tuple{3, 4, -1, 1, 500, "0", "n", 0},              // MHA, key tail
                   std::tuple{2, 8, 2, 4, 700, "b", "n", 0},               // causal bottom-right
                   std::tuple{1, 4, 1, 16, 2048, "b", "n", 0},             // causal, GQA ratio 4
                   std::tuple{2, 8, 2, 16, 1000, "b:127,0", "n", 1},       // gpt-oss
                   std::tuple{1, 8, 2, 4, 2048, "b:1023,0,4", "n", 0},     // sink tokens
                   std::tuple{2, 4, 1, 1, 300, "0", "n", 1},               // sink logit
                   std::tuple{1, 2, -1, 55, 256, "b", "e", 0},             // elementwise bias
                   std::tuple{2, 4, 2, 127, 300, "b:1023,0,4", "n", 1}))); // 127 = tile - 1

TEST_P(QuantScaleShortQuery, DataTypeConfig)
{
    auto [hdim, qscale, lse, dims] = GetParam();
    RunQuantScaleHdim(hdim, {mode_enum::batch, qscale, lse, dims});
}

// Decode without Pack-GQA in both layouts; asserts which decode kernel each shape reaches.
using MergedDecodeDims = std::tuple<int, int, int, int, int, std::string, int, bool>;

class QuantScaleMergedDecode
    : public TestWithParam<std::tuple<int, const char*, bool, MergedDecodeDims>>
{
};

// "other": neither qr_tdm_fp8_sched nor qr_tdm_pingpong; "unmerged": one of the two on unmerged
// heads; "packgqa": on merged heads.
std::string DecodeKernelOf(const std::string& kernel_name)
{
    if(!IsFp8TdmKernel(kernel_name))
        return "other";
    return kernel_name.find("_packgqa_") == std::string::npos ? "unmerged" : "packgqa";
}

// The rows of the largest Q tile a decode kernel folds query heads into.
constexpr int kMergedDecodeMaxRows = 128;

// A decode call runs qr_tdm_fp8_sched or qr_tdm_pingpong wherever its (batch, head) pairs leave
// the grid at most one block a CU; a fuller grid may go to qr_tdm. A kernel on merged heads
// folds a KV head's query heads into rows of its tile ("_b<M>x" in its name): the heads are
// b*h*s*d or hold a single query, there are several per KV head unless the tile is the
// one-wavefront one, and the folded rows fit M. Several heads per KV head whose folded rows
// fit the largest tile are folded: a single query each under any mask, more queries without
// one, unless the fold leaves the grid short (fmha_fwd_pack_gqa_leaves_grid_short).
void ExpectDecodeKernel(const std::string& kernel_name,
                        int batch,
                        int nhead,
                        int nhead_k,
                        int seqlen_q,
                        bool perm,
                        bool masked)
{
    const std::string kind = DecodeKernelOf(kernel_name);
    const int ratio        = nhead_k < 0 ? 1 : nhead / nhead_k;
    const bool folds       = ratio > 1 && seqlen_q * ratio <= kMergedDecodeMaxRows &&
                       (seqlen_q == 1 || (perm && !masked));
    if(folds &&
       !fmha_fwd_pack_gqa_leaves_grid_short(batch, nhead, ratio, seqlen_q, ck_tile::get_num_cus()))
        EXPECT_EQ(kind, "packgqa") << kernel_name;
    if(kind == "other")
    {
        ASSERT_GT(batch * nhead, static_cast<int>(ck_tile::get_num_cus())) << kernel_name;
        EXPECT_NE(kernel_name.find("_qr_tdm_"), std::string::npos) << kernel_name;
        EXPECT_EQ(kernel_name.find("_qr_tdm_sched_"), std::string::npos) << kernel_name;
        return;
    }
    std::smatch tile;
    ASSERT_TRUE(std::regex_search(kernel_name, tile, std::regex("_b([0-9]+)x"))) << kernel_name;
    const bool fits = seqlen_q * ratio <= std::stoi(tile[1]);
    if(kind == "packgqa")
    {
        EXPECT_TRUE(seqlen_q == 1 || perm) << kernel_name;
        EXPECT_TRUE(fits) << kernel_name;
        if(kernel_name.find("_r1x1x1_r1x1x1_") == std::string::npos)
            EXPECT_GT(ratio, 1) << kernel_name;
    }
    else if(seqlen_q == 1 && ratio > 1)
        EXPECT_FALSE(fits) << kernel_name;
}

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleMergedDecode,
    Combine(Values(64, 128, 256),
            QScaleValues,
            FwdLseValues,                                                   // lse
            Values(MergedDecodeDims{2, 8, 2, 1, 1024, "0", 0, true},        // GQA 4, no mask
                   MergedDecodeDims{2, 8, 2, 1, 1024, "0", 0, false},       // same, b*s*h*d
                   MergedDecodeDims{1, 16, 2, 8, 700, "b", 0, true},        // 64 rows, causal
                   MergedDecodeDims{1, 16, 2, 8, 700, "b", 0, false},       // b*s*h*d, s > 1
                   MergedDecodeDims{2, 32, 2, 1, 513, "b:127,0", 1, false}, // gpt-oss, b*s*h*d
                   MergedDecodeDims{1, 32, 4, 8, 300, "0", 1, true},        // sink logit, 64 rows
                   MergedDecodeDims{2, 8, -1, 2, 300, "b", 0, true},        // MHA, 2 rows
                   MergedDecodeDims{1, 8, 1, 20, 300, "b", 0, true},        // 160 rows
                   MergedDecodeDims{2, 8, 2, 1, 0, "0", 1, true},  // empty KV, sink logit, 4 rows
                   MergedDecodeDims{2, 8, 2, 1, 0, "0", 0, true},  // empty KV, 4 rows
                   MergedDecodeDims{1, 16, 2, 8, 0, "0", 1, true}, // empty KV, sink logit, 64 rows
                   MergedDecodeDims{1, 16, 2, 8, 0, "0", 0, true}, // empty KV, 64 rows
                   MergedDecodeDims{1, 16, 2, 8, 5, "b", 1, true}, // fully masked rows, 64 rows
                   MergedDecodeDims{2, 8, 2, 4, 2, "b", 0, true},  // fully masked rows, 16 rows
                   MergedDecodeDims{1, 16, 2, 8, 8, "1", 0, true}, // square causal, 64 rows
                   MergedDecodeDims{2, 8, 2, 4, 4, "1", 0, true},  // square causal, 16 rows
                   MergedDecodeDims{1, 32, 2, 8, 700, "0", 0, true}, // full 128-row tile, key tail
                   MergedDecodeDims{1, 32, 4, 8, 2048, "b:128,30,512", 0, true}))); // sink tokens

void RunMergedDecode(
    int hdim, int hdim_v, const char* qscale, bool lse, const MergedDecodeDims& dims)
{
    if(!(kIsMxFp8Config || kIsFp8Config) || !ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "decode kernels are gfx125x FP8 only";
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str, init_sink, perm] = dims;
    const bool is_v_rowmajor = kIsMxFp8Config || def_is_v_rowmajor;

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(hdim),
        adjust_hdim(hdim_v),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        perm, // i_perm
        perm, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        is_v_rowmajor,
        lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,         // do_validation
        init_sink, // init_sink_value
        0,         // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    CHECK_FP8_TDM_RESULT_AT(result, is_v_rowmajor, qscale, hdim);
    ExpectDecodeKernel(kernel_name, batch, nhead, nhead_k, seqlen_q, perm, mask_str != "0");
}

TEST_P(QuantScaleMergedDecode, DataTypeConfig)
{
    auto [hdim, qscale, lse, dims] = GetParam();
    RunMergedDecode(hdim, hdim, qscale, lse, dims);
}

// Head dim 192 with a 128-wide V (D128 PV, K64 QK) on the rows of head dims 64 and 256.
class QuantScaleHdim192 : public TestWithParam<QuantScaleHdimParam>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleHdim192,
    Combine(ModeValues,
            QScaleValues,
            FwdLseValues,                                                   // lse
            Values(std::tuple{2, 2, 1, 55, 256, "0", "n", 0},               // GQA, short query
                   std::tuple{1, 3, -1, 300, 129, "0", "n", 0},             // query/key tails
                   std::tuple{2, 1, -1, 256, 256, "1", "n", 0},             // causal
                   std::tuple{1, 2, 1, 256, 700, "t:128,30", "n", 0},       // sliding window
                   std::tuple{2, 4, 1, 1024, 1024, "t:127,0", "n", 1},      // gpt-oss
                   std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512", "n", 1}, // sink tokens
                   std::tuple{1, 2, -1, 1000, 300, "b", "n", 1}, // sink logit, empty rows
                   std::tuple{2, 2, 1, 300, 1000, "0", "e", 0},  // elementwise bias
                   std::tuple{1, 2, -1, 256, 700, "t", "e", 1},  // bias, mask and sink logit
                   std::tuple{1, 2, 1, 300, 1000, "0", "n", 1},  // sink logit without a mask
                   std::tuple{1, 3, -1, 300, 129, "0", "e", 1},  // bias and sink logit, no mask
                   std::tuple{1, 3, -1, 500, 700, "b:128,30", "e", 0}, // bias, window past key 0
                   std::tuple{1, 2, 1, 256, 1000, "b:128,30,200", "e", 1}, // bias, sink tokens
                   std::tuple{1, 2, -1, 300, 512, "0", "n", 0})));         // MHA, key tile multiple

TEST_P(QuantScaleHdim192, DataTypeConfig) { RunQuantScaleHdim(192, GetParam(), 128); }

// Decode-length queries on head dim 192 / V 128, as QuantScaleShortQuery.
class QuantScaleShortQueryHdim192 : public TestWithParam<QuantScaleHdimParam>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleShortQueryHdim192,
    Combine(Values(mode_enum::batch),
            QScaleValues,
            FwdLseValues,                                                  // lse
            Values(std::tuple{2, 8, 2, 1, 1024, "0", "n", 0},              // GQA 4, Pack-GQA n/pt
                   std::tuple{3, 4, -1, 1, 500, "0", "n", 0},              // MHA, key tail
                   std::tuple{2, 8, 2, 4, 700, "b", "n", 0},               // causal bottom-right
                   std::tuple{1, 4, 1, 16, 2048, "b", "n", 0},             // causal, GQA ratio 4
                   std::tuple{2, 8, 2, 16, 1000, "b:127,0", "n", 1},       // gpt-oss
                   std::tuple{1, 8, 2, 4, 2048, "b:1023,0,4", "n", 0},     // sink tokens
                   std::tuple{2, 4, 1, 1, 300, "0", "n", 1},               // sink logit
                   std::tuple{1, 2, -1, 55, 256, "b", "e", 0},             // elementwise bias
                   std::tuple{2, 4, 2, 127, 300, "b:1023,0,4", "n", 1}))); // 127 = tile - 1

TEST_P(QuantScaleShortQueryHdim192, DataTypeConfig) { RunQuantScaleHdim(192, GetParam(), 128); }

// Decode kernel selection on head dim 192 / V 128, as QuantScaleMergedDecode.
class QuantScaleMergedDecodeHdim192
    : public TestWithParam<std::tuple<const char*, bool, MergedDecodeDims>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleMergedDecodeHdim192,
    Combine(QScaleValues,
            FwdLseValues,                                                   // lse
            Values(MergedDecodeDims{2, 8, 2, 1, 1024, "0", 0, true},        // GQA 4, no mask
                   MergedDecodeDims{2, 8, 2, 1, 1024, "0", 0, false},       // same, b*s*h*d
                   MergedDecodeDims{1, 16, 2, 8, 700, "b", 0, true},        // 64 rows, causal
                   MergedDecodeDims{1, 16, 2, 8, 700, "b", 0, false},       // b*s*h*d, s > 1
                   MergedDecodeDims{2, 32, 2, 1, 513, "b:127,0", 1, false}, // gpt-oss, b*s*h*d
                   MergedDecodeDims{1, 32, 4, 8, 300, "0", 1, true},        // sink logit, 64 rows
                   MergedDecodeDims{2, 8, -1, 2, 300, "b", 0, true},        // MHA, 2 rows
                   MergedDecodeDims{1, 8, 1, 20, 300, "b", 0, true},        // 160 rows
                   MergedDecodeDims{2, 64, 8, 4, 1000, "0", 0, true},       // GQA 8, 32 rows
                   MergedDecodeDims{1, 32, 4, 8, 700, "b:127,0", 1, true},  // masked sink, 64 rows
                   MergedDecodeDims{1, 32, 2, 1, 2048, "b:1023,0,4", 0, true}, // 16 groups
                   MergedDecodeDims{2, 8, 2, 1, 0, "0", 1, true},  // empty KV, sink logit, 4 rows
                   MergedDecodeDims{2, 8, 2, 1, 0, "0", 0, true},  // empty KV, 4 rows
                   MergedDecodeDims{1, 16, 2, 8, 0, "0", 1, true}, // empty KV, sink logit, 64 rows
                   MergedDecodeDims{1, 16, 2, 8, 0, "0", 0, true}, // empty KV, 64 rows
                   MergedDecodeDims{1, 16, 2, 8, 5, "b", 1, true}, // fully masked rows, 64 rows
                   MergedDecodeDims{2, 8, 2, 4, 2, "b", 0, true},  // fully masked rows, 16 rows
                   MergedDecodeDims{1, 16, 2, 8, 8, "1", 0, true}, // square causal, 64 rows
                   MergedDecodeDims{2, 8, 2, 4, 4, "1", 0, true},  // square causal, 16 rows
                   MergedDecodeDims{1, 32, 2, 8, 700, "0", 0, true}, // full 128-row tile, key tail
                   MergedDecodeDims{1, 32, 4, 8, 2048, "b:128,30,512", 0, true}))); // sink tokens

TEST_P(QuantScaleMergedDecodeHdim192, DataTypeConfig)
{
    auto [qscale, lse, dims] = GetParam();
    RunMergedDecode(192, 128, qscale, lse, dims);
}

// Elementwise bias with LSE, including the early exit of empty rows next to a sink logit.
class QuantScaleBiasLse : public QuantScale
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleBiasLse,
                         Combine(ModeValues,
                                 QScaleValues,
                                 Values(sink_kind::none, sink_kind::gptoss),
                                 Values(std::tuple{1, 3, -1, 300, 129, "0"},  // tails
                                        std::tuple{2, 2, -1, 1000, 300, "b"}, // early exit
                                        std::tuple{2, 4, 2, 1024, 1024, "t:128,30,512"})));

TEST_P(QuantScaleBiasLse, DataTypeConfig)
{
    auto [mode, qscale, sink, dims_mask]                       = GetParam();
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;
    SKIP_IF_FP8_UNSUPPORTED(def_is_v_rowmajor, "e");

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(128),
        adjust_hdim(128),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        def_is_v_rowmajor,
        true,  // lse
        0,     // page_block_size
        false, // use_cache_batch_idx
        "e",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        qscale_init_method(qscale),
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,                                 // do_validation
        sink == sink_kind::gptoss ? 1 : 0, // init_sink_value
        1,                                 // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
#ifdef CK_TILE_TEST_FMHA_NO_LSE
    EXPECT_EQ(result, fwd_result::no_instance);
#else
    CHECK_FP8_TDM_RESULT(result, def_is_v_rowmajor);
    ExpectFp8Tdm(kernel_name, def_is_v_rowmajor);
#endif
}

// MX batch instances without LSE, mask or sink.
class QuantScaleMxBase
    : public TestWithParam<std::tuple<bool, bool, std::tuple<int, int, int, int, int>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleMxBase);
INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleMxBase,
    Combine(EnableTestIf(ck_tile::is_any_of<DataTypeConfig, FmhaFwdMxFp8, FmhaFwdMxFp8Bf16>::value),
            LseVRowmajorValues,
            Values(std::tuple{1, 2, -1, 128, 128},   // one tile
                   std::tuple{2, 4, 2, 256, 256},    // GQA, tile multiple
                   std::tuple{2, 3, 1, 300, 1000},   // query/key tails
                   std::tuple{1, 2, -1, 1000, 161},  // seqlen_q > seqlen_k
                   std::tuple{2, 2, -1, 17, 333}))); // short query

TEST_P(QuantScaleMxBase, DataTypeConfig)
{
    auto [_, is_v_rowmajor, dims]                    = GetParam();
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k] = dims;
    SKIP_IF_FP8_UNSUPPORTED(is_v_rowmajor, "n");

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        batch,
        nhead,
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(128),
        adjust_hdim(128),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        is_v_rowmajor,
        false, // lse
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        "0",   // mask_str
        "mx",
        true, // is_rotary_interleaved
        1,    // num_splits
        "3",  // init_method
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        0, // init_sink_value
        1, // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    CHECK_FP8_TDM_RESULT(result, is_v_rowmajor);
    ExpectFp8Tdm(kernel_name, is_v_rowmajor);
}

// Batch mode with per-batch query/key lengths: workgroups past a batch's seqlen_q exit early.
using EarlyExitDims =
    std::tuple<int, int, int, int, int, std::vector<int>, std::vector<int>, std::string, bool>;

class QuantScaleBatchEarlyExit
    : public TestWithParam<std::tuple<std::tuple<int, int>, bool, EarlyExitDims>>
{
};

// Every head dim of the scheduled FP8 pipeline, as (hdim_q, hdim_v).
static const auto kEarlyExitHdims =
    kIsMxFp8Config || kIsFp8Config
        ? std::vector<std::tuple<int, int>>{{64, 64}, {128, 128}, {192, 128}, {256, 256}}
        : std::vector<std::tuple<int, int>>{};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleBatchEarlyExit);
INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    QuantScaleBatchEarlyExit,
    Combine(ValuesIn(kEarlyExitHdims),
            FwdLseValues, // lse
            // batch, nhead, nhead_k, seqlen_q, seqlen_k, q_eff_lens, kv_eff_lens, mask, bhsd
            Values(EarlyExitDims{3, 4, -1, 300, 400, {300, 64, 1}, {400, 100, 7}, "0", true},
                   EarlyExitDims{3, 8, 2, 300, 300, {129, 0, 257}, {300, 50, 300}, "b", false},
                   EarlyExitDims{2, 4, 1, 600, 512, {513, 17}, {}, "t:128,30", true},
                   // Merge-eligible decode shapes stay unmerged once cu_seqlen_q or _k is set.
                   EarlyExitDims{2, 8, 2, 1, 1024, {1, 1}, {}, "0", true},
                   EarlyExitDims{2, 16, 2, 8, 700, {}, {700, 9}, "b", true})));
INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwdQrTdm,
    QuantScaleBatchEarlyExit,
    Combine(ValuesIn(kQrTdmHdims),
            FwdLseValues, // lse
            Values(EarlyExitDims{3, 4, -1, 300, 400, {300, 64, 1}, {400, 100, 7}, "0", true},
                   EarlyExitDims{3, 8, 2, 300, 300, {129, 0, 257}, {300, 50, 300}, "b", false},
                   EarlyExitDims{2, 4, 1, 600, 512, {513, 17}, {}, "t:128,30", true})));

TEST_P(QuantScaleBatchEarlyExit, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    auto [hdims, lse, dims] = GetParam();
    auto [hdim, hdim_v]     = hdims;
    SKIP_IF_HDIM_NOT_BUILT(hdim);
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, q_eff, kv_eff, mask, perm] = dims;
    const char* qscale = kIsMxFp8Config ? "mx" : "bs";

    std::string kernel_name;
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        batch,
        nhead,
        nhead_k,
        {seqlen_q},
        {seqlen_k},
        hdim,
        hdim_v,
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        q_eff,
        kv_eff,
        0,    // rotary_dim
        perm, // i_perm
        perm, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        true, // is_v_rowmajor
        lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask,
        qscale,
        true, // is_rotary_interleaved
        1,    // num_splits
        "3",  // init_method
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        0, // init_sink_value
        1, // pack_gqa
        stream_config,
        std::nullopt,
        &kernel_name);
    CHECK_FP8_PIPELINE(result, kernel_name, hdim, true, qscale);
    if(!IsFp8QrTdmHdim(hdim))
        EXPECT_EQ(DecodeKernelOf(kernel_name), "unmerged") << kernel_name;
}

// Direct fmha_fwd() calls with arguments the runner never produces.
constexpr const char* DirectDataType()
{
    if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdFp8>)
        return "fp8";
    else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdMxFp8>)
        return "mxfp8";
    else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdMxFp8Bf16>)
        return "mxfp8bf16";
    else
        return "fp8bf16";
}

struct DirectCase
{
    int batch               = 2;
    int nhead               = 2;
    int nhead_k             = 1;
    int seqlen_q            = 200;
    int seqlen_k            = 700;
    int hdim_q              = 128;
    int hdim_v              = 128;
    std::string mask        = "0";
    quant_scale_enum qscale = quant_scale_enum::blockscale;
    int bss_q               = 128; // rows per Q descale array element
    int bss_q_value         = 128; // rows per distinct Q descale value
    int bss_kv              = 32;  // keys per K/V descale array element
    int bss_kv_value        = 32;  // keys per distinct K/V descale value
    int max_seqlen_q        = -1;
    int lse_head_pad        = 0;
    float scale_s           = -1.f; // negative: 1/sqrt(hdim_q)
    std::vector<float> sink;        // one logit per query head; empty for none
    std::vector<float> v_descales;  // the V descale values in turn; empty: random powers of two
};

struct DirectResult
{
    float rc = -1;
    std::string kernel;
    std::vector<float> o;
    std::vector<float> lse;
};

// Batch mode, b*h*s*d layout, row-major V, no LSE; inputs depend only on the shape.
DirectResult RunDirect(const DirectCase& c)
{
    using QDataType = typename FmhaFwdTypeConfig<DataTypeConfig>::QDataType;
    using ODataType = typename FmhaFwdTypeConfig<DataTypeConfig>::ODataType;
    const int b = c.batch, h = c.nhead, hk = c.nhead_k, sq = c.seqlen_q, sk = c.seqlen_k;
    const int dq = c.hdim_q, dv = c.hdim_v, lse_stride = sq + c.lse_head_pad;
    const bool bs   = c.qscale == quant_scale_enum::blockscale;
    const int nbq   = bs ? ck_tile::integer_divide_ceil(sq, c.bss_q > 0 ? c.bss_q : 128) : 1;
    const int nbk   = bs ? ck_tile::integer_divide_ceil(sk, c.bss_kv > 0 ? c.bss_kv : 32) : 1;
    const int nbval = bs ? ck_tile::integer_divide_ceil(sk, c.bss_kv_value) : 1;
    const int nbqv  = bs ? ck_tile::integer_divide_ceil(sq, c.bss_q_value) : 1;

    std::mt19937 gen(123);
    std::uniform_real_distribution<float> value(-2.f, 2.f), scale(0.5f, 1.5f);
    const auto fill = [&](int n) {
        std::vector<QDataType> t(n);
        for(auto& x : t)
            x = ck_tile::type_convert<QDataType>(value(gen));
        return t;
    };
    const auto q = fill(b * h * sq * dq), k = fill(b * hk * sk * dq), v = fill(b * hk * sk * dv);
    std::vector<float> q_val(b * h * nbqv), k_val(b * hk * nbval), v_val(b * hk * nbval);
    for(auto& x : q_val)
        x = scale(gen);
    for(auto& x : k_val)
        x = scale(gen);
    // The V descale must be a power of two.
    for(auto& x : v_val)
        x = std::ldexp(1.f, static_cast<int>(gen() % 3) - 1);
    for(std::size_t i = 0; !c.v_descales.empty() && i < v_val.size(); ++i)
        v_val[i] = c.v_descales[i % nbval % c.v_descales.size()];
    std::vector<float> q_ds(b * h * nbq), k_ds(b * hk * nbk), v_ds(b * hk * nbk);
    const int bq = c.bss_q > 0 ? c.bss_q : 128;
    for(int bh = 0; bh < b * h; ++bh)
        for(int i = 0; i < nbq; ++i)
            q_ds[bh * nbq + i] = q_val[bh * nbqv + (bs ? i * bq / c.bss_q_value : 0)];
    for(int bh = 0; bh < b * hk; ++bh)
        for(int i = 0; i < nbk; ++i)
        {
            const int j        = bs ? i * c.bss_kv / c.bss_kv_value : 0;
            k_ds[bh * nbk + i] = k_val[bh * nbval + j];
            v_ds[bh * nbk + i] = v_val[bh * nbval + j];
        }

    const auto upload = [](const auto& host) {
        auto dev = std::make_unique<ck_tile::DeviceMem>(
            std::max<std::size_t>(1, host.size() * sizeof(host[0])));
        dev->ToDevice(host.data());
        return dev;
    };
    const auto q_buf = upload(q), k_buf = upload(k), v_buf = upload(v);
    const auto qd_buf = upload(q_ds), kd_buf = upload(k_ds), vd_buf = upload(v_ds);
    const auto sink_buf = upload(c.sink.empty() ? std::vector<float>{0.f} : c.sink);
    ck_tile::DeviceMem o_buf(b * h * sq * dv * sizeof(ODataType));
    ck_tile::DeviceMem lse_buf(b * h * lse_stride * sizeof(float));
    o_buf.SetZero();
    lse_buf.SetZero();

    const mask_info mask = mask_info::decode(c.mask, sq, sk);
    const float scale_s  = c.scale_s < 0.f ? 1.f / std::sqrt(static_cast<float>(dq)) : c.scale_s;
    DirectResult r;
    fmha_fwd_args a{};
    a.selected_kernel_name   = &r.kernel;
    a.q_ptr                  = q_buf->GetDeviceBuffer();
    a.k_ptr                  = k_buf->GetDeviceBuffer();
    a.v_ptr                  = v_buf->GetDeviceBuffer();
    a.q_descale_ptr          = qd_buf->GetDeviceBuffer();
    a.k_descale_ptr          = kd_buf->GetDeviceBuffer();
    a.v_descale_ptr          = vd_buf->GetDeviceBuffer();
    a.o_ptr                  = o_buf.GetDeviceBuffer();
    a.lse_ptr                = lse_buf.GetDeviceBuffer();
    a.sink_ptr               = c.sink.empty() ? nullptr : sink_buf->GetDeviceBuffer();
    a.seqlen_q               = sq;
    a.seqlen_k               = sk;
    a.batch                  = b;
    a.max_seqlen_q           = c.max_seqlen_q < 0 ? sq : c.max_seqlen_q;
    a.hdim_q                 = dq;
    a.hdim_v                 = dv;
    a.nhead_q                = h;
    a.nhead_k                = hk;
    a.num_head_q_total       = h;
    a.scale_s                = scale_s;
    a.stride_q               = dq;
    a.stride_k               = dq;
    a.stride_v               = dv;
    a.stride_o               = dv;
    a.nhead_stride_q         = sq * dq;
    a.nhead_stride_k         = sk * dq;
    a.nhead_stride_v         = sk * dv;
    a.nhead_stride_o         = sq * dv;
    a.nhead_stride_lse       = lse_stride;
    a.nhead_stride_q_descale = nbq;
    a.nhead_stride_k_descale = nbk;
    a.nhead_stride_v_descale = nbk;
    a.batch_stride_q         = h * sq * dq;
    a.batch_stride_k         = hk * sk * dq;
    a.batch_stride_v         = hk * sk * dv;
    a.batch_stride_o         = h * sq * dv;
    a.batch_stride_lse       = h * lse_stride;
    a.batch_stride_q_descale = h * nbq;
    a.batch_stride_k_descale = hk * nbk;
    a.batch_stride_v_descale = hk * nbk;
    a.window_size_left       = mask.left;
    a.window_size_right      = mask.right;
    a.sink_size              = mask.sink;
    a.mask_type              = static_cast<ck_tile::index_t>(mask.type);
    a.block_scale_size_q     = c.bss_q;
    a.block_scale_size_kv    = c.bss_kv;

    const fmha_fwd_traits traits{dq,
                                 dv,
                                 DirectDataType(),
                                 false, // batch mode
                                 true,  // row-major V
                                 false, // no logits soft cap
                                 mask.type,
                                 bias_enum::no_bias,
                                 false, // no LSE
                                 false, // no dropout
                                 c.qscale,
                                 false, // no skip_min_seqlen_q
                                 mask.sink > 0 || !c.sink.empty()};
    r.rc = fmha_fwd(traits, a, ck_tile::stream_config{nullptr, false});
    if(r.rc < 0)
        return r;
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    std::vector<ODataType> o(b * h * sq * dv);
    o_buf.FromDevice(o.data());
    r.o.resize(o.size());
    std::transform(o.begin(), o.end(), r.o.begin(), [](ODataType x) {
        return ck_tile::type_convert<float>(x);
    });
    r.lse.resize(b * h * lse_stride);
    lse_buf.FromDevice(r.lse.data());
    EXPECT_TRUE(std::all_of(r.lse.begin(), r.lse.end(), [](float x) { return x == 0.f; }));
    return r;
}

bool SameBits(const std::vector<float>& x, const std::vector<float>& y)
{
    return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
}

bool NearlyEqual(const std::vector<float>& x, const std::vector<float>& y, float rtol, float atol)
{
    return x.size() == y.size() && std::equal(x.begin(), x.end(), y.begin(), [&](float a, float b) {
               return std::isfinite(a) && std::isfinite(b) &&
                      std::abs(a - b) <= atol + rtol * std::max(std::abs(a), std::abs(b));
           });
}

// Max absolute and relative (to the larger magnitude) difference of two equally sized vectors.
std::pair<float, float> MaxDiff(const std::vector<float>& x, const std::vector<float>& y)
{
    float abs_diff = 0.f, rel_diff = 0.f;
    for(std::size_t i = 0; i < x.size() && i < y.size(); ++i)
    {
        const float d = std::abs(x[i] - y[i]), m = std::max(std::abs(x[i]), std::abs(y[i]));
        abs_diff = std::max(abs_diff, d);
        if(m > 0.f)
            rel_diff = std::max(rel_diff, d / m);
    }
    return {abs_diff, rel_diff};
}

static const auto kDirectHdims =
    kIsFp8Config ? kEarlyExitHdims : std::vector<std::tuple<int, int>>{};
static const auto kQrTdmDirectHdims =
    kIsFp8Config ? kQrTdmHdims : std::vector<std::tuple<int, int>>{};

// K/V descale blocks of 64-256 keys must match the same values spelled out per 32 keys.
class QuantScaleBlockScaleKv
    : public TestWithParam<std::tuple<std::tuple<int, int>, int, std::string>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleBlockScaleKv);
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleBlockScaleKv,
                         Combine(ValuesIn(kDirectHdims),
                                 Values(64, 128, 256), // block_scale_size_kv
                                 // window starts mid-block for 256; sink tokens jump to it
                                 Values("0", "b:128,30", "b:128,30,200")));
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwdQrTdm,
                         QuantScaleBlockScaleKv,
                         Combine(ValuesIn(kQrTdmDirectHdims),
                                 Values(64, 128, 256), // block_scale_size_kv
                                 Values("0", "b:128,30", "b:128,30,200")));

TEST_P(QuantScaleBlockScaleKv, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    auto [hdims, bss_kv, mask] = GetParam();
    DirectCase c;
    std::tie(c.hdim_q, c.hdim_v) = hdims;
    SKIP_IF_HDIM_NOT_BUILT(c.hdim_q);
    c.mask   = mask;
    c.bss_kv = c.bss_kv_value = bss_kv;
    const auto wide           = RunDirect(c);
    c.bss_kv                  = 32;
    const auto narrow         = RunDirect(c);
    if(wide.rc < 0 && !BuildHasFp8Scale("bs", c.hdim_q))
        GTEST_SKIP() << "This build has no block-scale instance at this head dim";
    ASSERT_GE(wide.rc, 0) << wide.kernel;
    ASSERT_GE(narrow.rc, 0) << narrow.kernel;
    ExpectFp8Pipeline(c.hdim_q, wide.kernel, true);
    EXPECT_EQ(wide.kernel, narrow.kernel);
    EXPECT_TRUE(std::any_of(wide.o.begin(), wide.o.end(), [](float x) { return x != 0.f; }));
    EXPECT_TRUE(SameBits(wide.o, narrow.o));
}

// qr_tdm_fp8_sched rejects scale blocks that split its M tile or a 32-key group; zero ones fail.
class QuantScaleBlockScaleReject : public TestWithParam<std::tuple<bool, std::tuple<int, int>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleBlockScaleReject);
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleBlockScaleReject,
                         Combine(EnableTestIf(kIsFp8Config),
                                 Values(std::tuple{128, 0},
                                        std::tuple{128, 16},
                                        std::tuple{128, 48},
                                        std::tuple{0, 128})));

TEST_P(QuantScaleBlockScaleReject, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    DirectCase c;
    std::tie(c.bss_q, c.bss_kv) = std::get<1>(GetParam());
    const auto r                = RunDirect(c);
    // qr_tdm, when built, may take a call that qr_tdm_fp8_sched leaves.
    if(c.bss_q > 0 && c.bss_kv > 0 && r.rc >= 0)
        EXPECT_EQ(DecodeKernelOf(r.kernel), "other") << r.kernel;
    else
        EXPECT_LT(r.rc, 0) << r.kernel;
}

// d64/d128 Q scale blocks of 64 rows split sched's M128 tile: they run on the bm0=64 qr_tdm tile
// and must match the same values spelled out per 128 rows, which sched runs.
class QuantScaleBlockScaleQ64 : public TestWithParam<std::tuple<int, std::string>>
{
};

static const auto kQ64Hdims = kIsFp8Config ? std::vector<int>{64, 128} : std::vector<int>{};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleBlockScaleQ64);
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleBlockScaleQ64,
                         Combine(ValuesIn(kQ64Hdims), Values("0", "b:128,30")));

TEST_P(QuantScaleBlockScaleQ64, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    auto [hdim, mask] = GetParam();
    SKIP_IF_HDIM_NOT_BUILT(hdim);
    DirectCase c;
    c.hdim_q = c.hdim_v = hdim;
    c.mask              = mask;
    c.bss_kv = c.bss_kv_value = 128;
    c.bss_q                   = 64;
    c.bss_q_value             = 128;
    const auto q64            = RunDirect(c);
    c.bss_q                   = 128;
    const auto q128           = RunDirect(c);
    ASSERT_GE(q64.rc, 0) << q64.kernel;
    ASSERT_GE(q128.rc, 0) << q128.kernel;
    EXPECT_NE(q64.kernel.find("_qr_tdm_"), std::string::npos) << q64.kernel;
    EXPECT_NE(q64.kernel.find("_b64x128x"), std::string::npos) << q64.kernel;
    EXPECT_EQ(DecodeKernelOf(q64.kernel), "other") << q64.kernel;
    EXPECT_EQ(DecodeKernelOf(q128.kernel), "unmerged") << q128.kernel;
    EXPECT_TRUE(std::all_of(q64.o.begin(), q64.o.end(), [](float x) { return std::isfinite(x); }));
    EXPECT_TRUE(std::any_of(q64.o.begin(), q64.o.end(), [](float x) { return x != 0.f; }));
    const auto [max_abs, max_rel] = MaxDiff(q64.o, q128.o);
    RecordProperty("max_abs_diff", std::to_string(max_abs));
    RecordProperty("max_rel_diff", std::to_string(max_rel));
    EXPECT_TRUE(NearlyEqual(q64.o, q128.o, 5e-2f, 2e-2f))
        << "max_abs_diff " << max_abs << " max_rel_diff " << max_rel << ": " << q64.kernel << " vs "
        << q128.kernel;
}

// A larger max_seqlen_q prevents head merging; an unused LSE stride must not affect it.
class QuantScaleMergeStride
    : public TestWithParam<std::tuple<std::tuple<int, int>, std::tuple<int, int, int, int>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleMergeStride);
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleMergeStride,
                         Combine(ValuesIn(kDirectHdims),
                                 Values(std::tuple{2, 8, 2, 2},     // 8 rows, one-wavefront
                                        std::tuple{1, 16, 2, 8}))); // 64 rows, merged-GQA

TEST_P(QuantScaleMergeStride, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    auto [hdims, dims] = GetParam();
    DirectCase c;
    std::tie(c.hdim_q, c.hdim_v)                      = hdims;
    std::tie(c.batch, c.nhead, c.nhead_k, c.seqlen_q) = dims;
    c.seqlen_k                                        = 300;
    c.qscale                                          = quant_scale_enum::pertensor;
    const auto merged                                 = RunDirect(c);
    ASSERT_GE(merged.rc, 0) << merged.kernel;
    ExpectDecodeKernel(merged.kernel, c.batch, c.nhead, c.nhead_k, c.seqlen_q, true, c.mask != "0");
    for(int pad : {0, 1})
    {
        DirectCase u     = c;
        u.max_seqlen_q   = pad ? -1 : c.seqlen_q + 1;
        u.lse_head_pad   = pad;
        const auto plain = RunDirect(u);
        ASSERT_GE(plain.rc, 0) << plain.kernel;
        if(pad)
            EXPECT_EQ(DecodeKernelOf(plain.kernel), DecodeKernelOf(merged.kernel)) << plain.kernel;
        else
            EXPECT_EQ(DecodeKernelOf(plain.kernel), "unmerged") << plain.kernel;
        EXPECT_TRUE(SameBits(plain.o, merged.o)) << plain.kernel;
    }
}

// An infinite sink logit takes the whole row (O = 0); a NaN one poisons it.
class QuantScaleSinkNonFinite
    : public TestWithParam<std::tuple<std::tuple<int, int>, std::tuple<int, int, int, int>, bool>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleSinkNonFinite);
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleSinkNonFinite,
                         Combine(ValuesIn(kDirectHdims),
                                 Values(std::tuple{2, 2, 1, 200}, // tiled
                                        std::tuple{2, 8, 2, 1},   // one-wavefront
                                        std::tuple{1, 16, 2, 8}), // merged-GQA
                                 Bool()));                        // NaN
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwdQrTdm,
                         QuantScaleSinkNonFinite,
                         Combine(ValuesIn(kQrTdmDirectHdims),
                                 Values(std::tuple{2, 2, 1, 200}), // tiled
                                 Bool()));                         // NaN

TEST_P(QuantScaleSinkNonFinite, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    auto [hdims, dims, nan] = GetParam();
    DirectCase c;
    std::tie(c.hdim_q, c.hdim_v) = hdims;
    SKIP_IF_HDIM_NOT_BUILT(c.hdim_q);
    std::tie(c.batch, c.nhead, c.nhead_k, c.seqlen_q) = dims;
    c.seqlen_k                                        = 300;
    c.qscale                                          = quant_scale_enum::pertensor;
    const float bad =
        nan ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    // Odd query heads keep a finite logit.
    for(int i = 0; i < c.nhead; ++i)
        c.sink.push_back(i % 2 ? 0.5f : bad);
    const auto r = RunDirect(c);
    ASSERT_GE(r.rc, 0) << r.kernel;
    ExpectFp8Pipeline(c.hdim_q, r.kernel, true);
    const int dv = c.hdim_v, sq = c.seqlen_q;
    for(int bh = 0; bh < c.batch * c.nhead; ++bh)
    {
        const bool finite = (bh % c.nhead) % 2;
        for(int i = 0; i < sq; ++i)
        {
            for(int j = 0; j < dv; ++j)
            {
                const float o = r.o[(bh * sq + i) * dv + j];
                EXPECT_TRUE(finite ? std::isfinite(o) : nan ? std::isnan(o) : o == 0.f) << o;
            }
        }
    }
}

// A score scale of 0 makes every score 0, like one that is too small to matter: attention is
// uniform over the unmasked keys, next to the sink logit when there is one.
class QuantScaleZeroScale
    : public TestWithParam<std::tuple<std::tuple<int, int>,
                                      quant_scale_enum,
                                      std::tuple<int, int, int, int, std::string>,
                                      bool>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleZeroScale);
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleZeroScale,
                         Combine(ValuesIn(kDirectHdims),
                                 Values(quant_scale_enum::no_scale,
                                        quant_scale_enum::pertensor,
                                        quant_scale_enum::perhead,
                                        quant_scale_enum::blockscale),
                                 // batch, nhead, nhead_k, seqlen_q, mask
                                 Values(std::tuple{2, 2, 1, 200, "0"},        // tiled
                                        std::tuple{2, 2, 1, 200, "b:128,30"}, // tiled, masked
                                        std::tuple{2, 8, 2, 1, "0"},          // one-wavefront
                                        std::tuple{1, 16, 2, 8, "0"}),        // merged-GQA
                                 Bool()));                                    // sink logit

TEST_P(QuantScaleZeroScale, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    auto [hdims, qscale, dims, sink] = GetParam();
    DirectCase c;
    std::tie(c.hdim_q, c.hdim_v) = hdims;
    SKIP_IF_HDIM_NOT_BUILT(c.hdim_q);
    std::tie(c.batch, c.nhead, c.nhead_k, c.seqlen_q, c.mask) = dims;
    c.seqlen_k                                                = 300;
    c.qscale                                                  = qscale;
    // logits near log(seqlen_k), so the sink and the keys share the row
    for(int i = 0; sink && i < c.nhead; ++i)
        c.sink.push_back(4.5f + 0.25f * static_cast<float>(i));
    c.scale_s       = 0.f;
    const auto zero = RunDirect(c);
    c.scale_s       = 1e-12f;
    const auto tiny = RunDirect(c);
    if(zero.rc < 0 && !BuildHasFp8Scale(qscale == quant_scale_enum::perhead      ? "ph"
                                        : qscale == quant_scale_enum::blockscale ? "bs"
                                                                                 : "n",
                                        c.hdim_q))
        GTEST_SKIP() << "This build has no instance of this scale at the head dim";
    ASSERT_GE(zero.rc, 0) << zero.kernel;
    ExpectFp8Pipeline(c.hdim_q, zero.kernel, true);
    EXPECT_EQ(zero.kernel, tiny.kernel);
    const auto [max_abs, max_rel] = MaxDiff(zero.o, tiny.o);
    EXPECT_TRUE(NearlyEqual(zero.o, tiny.o, 1e-2f, 1e-4f))
        << "O[0] " << zero.o[0] << " vs " << tiny.o[0] << ", max_abs_diff " << max_abs << ": "
        << zero.kernel;
    EXPECT_TRUE(std::any_of(zero.o.begin(), zero.o.end(), [](float x) { return x != 0.f; }));
}

// V blocks of a descale next to nothing (a quantizer's floor for a block of zeros) between blocks
// of a large one add nothing, like the ones of a zero descale.
class QuantScaleTinyVDescale
    : public TestWithParam<
          std::tuple<std::tuple<int, int>, std::tuple<int, int, int, int>, int, float>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantScaleTinyVDescale);
INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         QuantScaleTinyVDescale,
                         Combine(ValuesIn(kDirectHdims),
                                 // batch, nhead, nhead_k, seqlen_q
                                 Values(std::tuple{2, 2, 1, 200}, // tiled
                                        std::tuple{2, 8, 2, 1},   // one-wavefront
                                        std::tuple{1, 16, 2, 8}), // merged-GQA
                                 Values(32, 128),                 // block_scale_size_kv
                                 Values(std::numeric_limits<float>::min(),
                                        std::numeric_limits<float>::denorm_min())));

TEST_P(QuantScaleTinyVDescale, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "qr_tdm_fp8_sched is gfx125x only";
    auto [hdims, dims, bss_kv, tiny] = GetParam();
    DirectCase c;
    std::tie(c.hdim_q, c.hdim_v) = hdims;
    SKIP_IF_HDIM_NOT_BUILT(c.hdim_q);
    std::tie(c.batch, c.nhead, c.nhead_k, c.seqlen_q) = dims;
    c.bss_kv = c.bss_kv_value = bss_kv;
    c.v_descales              = {1024.f, 0.f};
    const auto zero           = RunDirect(c);
    c.v_descales              = {1024.f, tiny};
    const auto floor          = RunDirect(c);
    if(zero.rc < 0 && !BuildHasFp8Scale("bs", c.hdim_q))
        GTEST_SKIP() << "This build has no block-scale instance at this head dim";
    ASSERT_GE(zero.rc, 0) << zero.kernel;
    ExpectFp8Pipeline(c.hdim_q, zero.kernel, true);
    EXPECT_EQ(zero.kernel, floor.kernel);
    EXPECT_TRUE(std::any_of(zero.o.begin(), zero.o.end(), [](float x) { return x != 0.f; }));
    EXPECT_TRUE(SameBits(zero.o, floor.o)) << "O[0] " << zero.o[0] << " vs " << floor.o[0];
}

// MX dispatch on zero data: unfoldable Q scale strides and group mode without V scale starts.
float RunMxProbe(bool group, int q_scale_head_pad, bool v_scale_seqstart, std::string& kernel)
{
    const int h = 8, hk = 2, sq = 2, sk = 256, d = 128, ds = d / 32, sv = sk / 32;
    constexpr std::size_t kSlot = 1 << 20;
    ck_tile::DeviceMem arena(8 * kSlot);
    arena.SetZero();
    const auto slot = [&](int i) {
        return static_cast<char*>(arena.GetDeviceBuffer()) + i * kSlot;
    };
    const std::vector<int32_t> seqstarts{0, sq, 0, sk, 0, sv};
    HIP_CHECK_ERROR(hipMemcpy(
        slot(7), seqstarts.data(), seqstarts.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    const auto* starts = reinterpret_cast<const int32_t*>(slot(7));

    fmha_fwd_args a{};
    a.selected_kernel_name   = &kernel;
    a.q_ptr                  = slot(0);
    a.k_ptr                  = slot(1);
    a.v_ptr                  = slot(2);
    a.q_descale_ptr          = slot(3);
    a.k_descale_ptr          = slot(4);
    a.v_descale_ptr          = slot(5);
    a.o_ptr                  = slot(6);
    a.lse_ptr                = slot(6) + kSlot / 2;
    a.seqstart_q_ptr         = group ? starts : nullptr;
    a.seqstart_k_ptr         = group ? starts + 2 : nullptr;
    a.seqstart_v_scale_ptr   = group && v_scale_seqstart ? starts + 4 : nullptr;
    a.seqlen_q               = sq;
    a.seqlen_k               = sk;
    a.batch                  = 1;
    a.max_seqlen_q           = sq;
    a.hdim_q                 = d;
    a.hdim_v                 = d;
    a.nhead_q                = h;
    a.nhead_k                = hk;
    a.num_head_q_total       = h;
    a.scale_s                = 1.f / std::sqrt(static_cast<float>(d));
    a.stride_q               = d;
    a.stride_k               = d;
    a.stride_v               = d;
    a.stride_o               = d;
    a.nhead_stride_q         = sq * d;
    a.nhead_stride_k         = sk * d;
    a.nhead_stride_v         = sk * d;
    a.nhead_stride_o         = sq * d;
    a.nhead_stride_lse       = sq;
    a.batch_stride_q         = h * sq * d;
    a.batch_stride_k         = hk * sk * d;
    a.batch_stride_v         = hk * sk * d;
    a.batch_stride_o         = h * sq * d;
    a.batch_stride_lse       = h * sq;
    a.stride_q_descale       = ds;
    a.stride_k_descale       = ds;
    a.stride_v_descale       = sv;
    a.nhead_stride_q_descale = sq * ds + q_scale_head_pad;
    a.nhead_stride_k_descale = sk * ds;
    a.nhead_stride_v_descale = d * sv;
    a.batch_stride_q_descale = h * a.nhead_stride_q_descale;
    a.batch_stride_k_descale = hk * sk * ds;
    a.batch_stride_v_descale = hk * d * sv;
    a.window_size_left       = -1;
    a.window_size_right      = -1;

    const fmha_fwd_traits traits{d,
                                 d,
                                 DirectDataType(),
                                 group,
                                 true,  // row-major V
                                 false, // no logits soft cap
                                 mask_enum::no_mask,
                                 bias_enum::no_bias,
                                 false, // no LSE
                                 false, // no dropout
                                 quant_scale_enum::mx};
    const float rc = fmha_fwd(traits, a, ck_tile::stream_config{nullptr, false});
    if(rc >= 0)
        HIP_CHECK_ERROR(hipDeviceSynchronize());
    return rc;
}

TEST(TestCkTileFmhaFwd, QuantScaleMxDispatch)
{
    if(!kIsMxFp8Config || !ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "gfx125x MX only";
    std::string kernel;
    EXPECT_GE(RunMxProbe(false, 0, true, kernel), 0) << kernel;
    EXPECT_EQ(DecodeKernelOf(kernel), "packgqa") << kernel;
    EXPECT_GE(RunMxProbe(false, 4, true, kernel), 0) << kernel;
    EXPECT_EQ(DecodeKernelOf(kernel), "unmerged") << kernel;
    EXPECT_GE(RunMxProbe(true, 0, true, kernel), 0) << kernel;
    EXPECT_EQ(DecodeKernelOf(kernel), "unmerged") << kernel;
    kernel.clear();
    EXPECT_LT(RunMxProbe(true, 0, false, kernel), 0) << kernel;
    EXPECT_EQ(DecodeKernelOf(kernel), "unmerged") << kernel;
}

// MX scales on random FP8 data, dispatched under the given data type string.
DirectResult RunMxAlias(const std::string& data_type, bool group, int sq)
{
    using ODataType = typename FmhaFwdTypeConfig<DataTypeConfig>::ODataType;
    const int h = 8, hk = 2, sk = 256, d = 128, ds = d / 32, sv = sk / 32;
    std::mt19937 gen(321);
    std::uniform_real_distribution<float> value(-2.f, 2.f);
    std::vector<ck_tile::fp8_t> q(h * sq * d), k(hk * sk * d), v(hk * sk * d);
    for(auto* t : {&q, &k, &v})
        for(auto& x : *t)
            x = ck_tile::type_convert<ck_tile::fp8_t>(value(gen));
    // E8M0 exponents of 0.5, 1 and 2.
    std::vector<uint8_t> qs(h * sq * ds), ks(hk * sk * ds), vs(hk * d * sv);
    for(auto* t : {&qs, &ks, &vs})
        for(auto& x : *t)
            x = static_cast<uint8_t>(126 + gen() % 3);
    const std::vector<int32_t> seqstarts{0, sq, 0, sk, 0, sv};
    const auto upload = [](const auto& host) {
        auto dev = std::make_unique<ck_tile::DeviceMem>(host.size() * sizeof(host[0]));
        dev->ToDevice(host.data());
        return dev;
    };
    const auto q_buf = upload(q), k_buf = upload(k), v_buf = upload(v);
    const auto qs_buf = upload(qs), ks_buf = upload(ks), vs_buf = upload(vs);
    const auto starts_buf = upload(seqstarts);
    const auto* starts    = static_cast<const int32_t*>(starts_buf->GetDeviceBuffer());
    ck_tile::DeviceMem o_buf(h * sq * d * sizeof(ODataType)), lse_buf(h * sq * sizeof(float));
    o_buf.SetZero();
    lse_buf.SetZero();

    DirectResult r;
    fmha_fwd_args a{};
    a.selected_kernel_name   = &r.kernel;
    a.q_ptr                  = q_buf->GetDeviceBuffer();
    a.k_ptr                  = k_buf->GetDeviceBuffer();
    a.v_ptr                  = v_buf->GetDeviceBuffer();
    a.q_descale_ptr          = qs_buf->GetDeviceBuffer();
    a.k_descale_ptr          = ks_buf->GetDeviceBuffer();
    a.v_descale_ptr          = vs_buf->GetDeviceBuffer();
    a.o_ptr                  = o_buf.GetDeviceBuffer();
    a.lse_ptr                = lse_buf.GetDeviceBuffer();
    a.seqstart_q_ptr         = group ? starts : nullptr;
    a.seqstart_k_ptr         = group ? starts + 2 : nullptr;
    a.seqstart_v_scale_ptr   = group ? starts + 4 : nullptr;
    a.seqlen_q               = sq;
    a.seqlen_k               = sk;
    a.batch                  = 1;
    a.max_seqlen_q           = sq;
    a.hdim_q                 = d;
    a.hdim_v                 = d;
    a.nhead_q                = h;
    a.nhead_k                = hk;
    a.num_head_q_total       = h;
    a.scale_s                = 1.f / std::sqrt(static_cast<float>(d));
    a.stride_q               = d;
    a.stride_k               = d;
    a.stride_v               = d;
    a.stride_o               = d;
    a.nhead_stride_q         = sq * d;
    a.nhead_stride_k         = sk * d;
    a.nhead_stride_v         = sk * d;
    a.nhead_stride_o         = sq * d;
    a.nhead_stride_lse       = sq;
    a.batch_stride_q         = h * sq * d;
    a.batch_stride_k         = hk * sk * d;
    a.batch_stride_v         = hk * sk * d;
    a.batch_stride_o         = h * sq * d;
    a.batch_stride_lse       = h * sq;
    a.stride_q_descale       = ds;
    a.stride_k_descale       = ds;
    a.stride_v_descale       = sv;
    a.nhead_stride_q_descale = sq * ds;
    a.nhead_stride_k_descale = sk * ds;
    a.nhead_stride_v_descale = d * sv;
    a.batch_stride_q_descale = h * sq * ds;
    a.batch_stride_k_descale = hk * sk * ds;
    a.batch_stride_v_descale = hk * d * sv;
    a.window_size_left       = -1;
    a.window_size_right      = -1;

    const fmha_fwd_traits traits{d,
                                 d,
                                 data_type,
                                 group,
                                 true,  // row-major V
                                 false, // no logits soft cap
                                 mask_enum::no_mask,
                                 bias_enum::no_bias,
                                 false, // no LSE
                                 false, // no dropout
                                 quant_scale_enum::mx};
    r.rc = fmha_fwd(traits, a, ck_tile::stream_config{nullptr, false});
    if(r.rc < 0)
        return r;
    HIP_CHECK_ERROR(hipDeviceSynchronize());
    std::vector<ODataType> o(h * sq * d);
    o_buf.FromDevice(o.data());
    r.o.resize(o.size());
    std::transform(o.begin(), o.end(), r.o.begin(), [](ODataType x) {
        return ck_tile::type_convert<float>(x);
    });
    r.lse.resize(h * sq);
    lse_buf.FromDevice(r.lse.data());
    EXPECT_TRUE(std::all_of(r.lse.begin(), r.lse.end(), [](float x) { return x == 0.f; }));
    return r;
}

// fp8/fp8bf16 with MX scales run the mxfp8/mxfp8bf16 kernel and give its exact output.
TEST(TestCkTileFmhaFwd, QuantScaleMxFromFp8)
{
    if(!kIsFp8Config || !ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "gfx125x FP8 only";
    const std::string dtype = DirectDataType();
    for(auto [group, sq] : {std::pair{false, 1}, std::pair{false, 200}, std::pair{true, 200}})
    {
        const auto alias = RunMxAlias(dtype, group, sq);
        const auto mx    = RunMxAlias("mx" + dtype, group, sq);
        ASSERT_GE(alias.rc, 0) << alias.kernel;
        ASSERT_GE(mx.rc, 0) << mx.kernel;
        EXPECT_EQ(alias.kernel, mx.kernel);
        EXPECT_NE(alias.kernel.find("_mx" + dtype + "_"), std::string::npos) << alias.kernel;
        // Decode runs qr_tdm_pingpong, the longer queries qr_tdm_fp8_sched.
        EXPECT_NE(alias.kernel.find(sq <= 16 ? "qr_tdm_pingpong" : "qr_tdm_fp8_sched"),
                  std::string::npos)
            << alias.kernel;
        EXPECT_TRUE(std::any_of(alias.o.begin(), alias.o.end(), [](float x) { return x != 0.f; }));
        EXPECT_TRUE(SameBits(alias.o, mx.o));
    }
}
#endif

// ---------------------------------------------------------------
// Negative tests: padding not supported with appendkv/splitkv/pagedkv
// ---------------------------------------------------------------

#if CK_TILE_FMHA_FWD_APPENDKV_API
TEST(TestCkTileFmhaFwd, AppendKvWithBatchEffLensShouldFail)
{
    // batch mode effective lengths simulate padding
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        2,          // batch
        4,          // nhead
        -1,         // nhead_k
        {128},      // seqlen_qs
        {128},      // seqlen_ks
        64,         // hdim_q
        64,         // hdim_v
        32,         // seqlen_knew -> triggers appendkv
        {},         // seqlen_qpads
        {},         // seqlen_kpads
        {100, 120}, // q_eff_lens_per_batch
        {90, 110},  // kv_eff_lens_per_batch
        0,          // rotary_dim
        true,       // i_perm
        true,       // o_perm
        0,          // scale_s
        0,          // logits_soft_cap
        def_is_v_rowmajor,
        def_lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        "0",   // mask
        qscale_str,
        true, // is_rotary_interleaved
        1,    // num_splits
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        0,
        1, // init_sink
        0, // pack_gqa
        stream_config);
    ASSERT_EQ(result, fwd_result::invalid_args);
}
#endif

#if CK_TILE_FMHA_FWD_SPLITKV_API
TEST(TestCkTileFmhaFwd, SplitKvWithGroupPaddingShouldFail)
{
    // group mode physical padding
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::group,
        2,          // batch
        4,          // nhead
        -1,         // nhead_k
        {96, 120},  // seqlen_qs logical
        {96, 120},  // seqlen_ks logical
        64,         // hdim_q
        64,         // hdim_v
        0,          // seqlen_knew
        {128, 128}, // seqlen_qpads
        {128, 128}, // seqlen_kpads
        {},         // q_eff
        {},         // kv_eff
        0,          // rotary_dim
        true,       // i_perm
        true,       // o_perm
        0,          // scale_s
        0,          // logits_soft_cap
        def_is_v_rowmajor,
        def_lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias
        0.0f,
        0,
        0,
        false,
        "0",
        qscale_str,
        true,
        2, // num_splits (>1 triggers splitkv)
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        0,
        1, // init_sink
        0, // pack_gqa
        stream_config);
    ASSERT_EQ(result, fwd_result::invalid_args);
}
#endif

#if CK_TILE_FMHA_FWD_SPLITKV_API
// The split-KV sink seed has to undo the scale_s the kernel divides out of the
// sink value, and how much it has to put back depends on whether the score path
// already folded scale_s in. Soft cap does fold it in, via LogitsTransform, so
// it needs the same seed as bias and alibi rather than the plain-path seed.
// Getting that wrong only shows up when a sink and a soft cap are used at once
// on a split, which no other case here does.
class SplitKvSinkSoftCap
    : public TestWithParam<std::tuple<std::tuple<int, int>, int, float, std::string>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKvSinkSoftCap);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKvSinkSoftCap,
                         Combine(SplitKVHDimValues,
                                 Values(1, 3),      // num_splits
                                 Values(0.f, 30.f), // logits_soft_cap
                                 Values("0", "b")));

TEST_P(SplitKvSinkSoftCap, DataTypeConfig)
{
    auto [hdims, num_splits, soft_cap, mask_str] = GetParam();
    auto [hdim_q, hdim_v]                        = hdims;

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        2,  // batch
        2,  // nhead
        -1, // nhead_k
        {256},
        {1024},
        hdim_q,
        hdim_v,
        0,     // seqlen_knew
        {-1},  // seqlen_qpads
        {-1},  // seqlen_kpads
        {},    // q_eff
        {},    // kv_eff
        0,     // rotary_dim
        true,  // i_perm
        false, // o_perm
        0,     // scale_s
        soft_cap,
        def_is_v_rowmajor,
        def_lse,
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale_str,
        true, // is_rotary_interleaved
        num_splits,
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation, without which this checks nothing
        1, // init_sink
        0, // pack_gqa
        stream_config);
    // This suite sets no kvcache, so num_splits == 1 is exactly when it
    // dispatches to the prefill API, whose test-build instance filter keeps
    // nlogits only: a soft cap there has no instance to match.
    if(num_splits == 1 && soft_cap != 0.f)
        CHECK_RESULT(result);
    else
        CHECK_SPLITKV_RESULT(result);
}

// SplitKvSinkSoftCap pins the mode to batch, the page size to 0 and the sink
// to on, so the rest of what a soft-capped split-kv kernel has to handle --
// group mode, paged KV, no sink -- had no numerical coverage. The cap is
// always on here; the axes above are what varies.
class SplitKvSoftCapTraits
    : public TestWithParam<std::tuple<std::tuple<int, int>, mode_enum, int, int>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKvSoftCapTraits);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKvSoftCapTraits,
                         Combine(SplitKVHDimValues,
                                 Values(mode_enum::batch, mode_enum::group),
                                 Values(0, 128), // page_block_size
                                 Values(0, 1))); // init_sink

TEST_P(SplitKvSoftCapTraits, DataTypeConfig)
{
    auto [hdims, mode, page_block_size, init_sink] = GetParam();
    auto [hdim_q, hdim_v]                          = hdims;

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        2,  // batch
        2,  // nhead
        -1, // nhead_k
        {256},
        {1024},
        hdim_q,
        hdim_v,
        0,     // seqlen_knew
        {-1},  // seqlen_qpads
        {-1},  // seqlen_kpads
        {},    // q_eff
        {},    // kv_eff
        0,     // rotary_dim
        true,  // i_perm
        false, // o_perm
        0,     // scale_s
        30.f,  // logits_soft_cap
        def_is_v_rowmajor,
        def_lse,
        page_block_size,
        false, // use_cache_batch_idx
        "n",   // bias
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        "0",   // mask_str
        qscale_str,
        true, // is_rotary_interleaved
        3,    // num_splits
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation, without which this checks nothing
        init_sink,
        0, // pack_gqa
        stream_config);
    CHECK_SPLITKV_RESULT(result);
}

// The sink logit has to enter the merged denominator exactly once. In the
// non-TDM split pipelines split 0 publishes it on its early exit, and a split
// with work seeds it when the split one back is empty; one empty leading split
// makes both fire, so the window masks below matter more than the split count.
class SplitKvSinkDoubleCount
    : public TestWithParam<std::tuple<std::tuple<int, int>, int, std::string>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKvSinkDoubleCount);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKvSinkDoubleCount,
                         Combine(SplitKVHDimValues,
                                 Values(2, 4), // num_splits
                                 Values("b:64,0",
                                        "xt:128",        // empty leading split
                                        "b:63,0,192"))); // sink prefix reaching the window

TEST_P(SplitKvSinkDoubleCount, DataTypeConfig)
{
    auto [hdims, num_splits, mask_str] = GetParam();
    auto [hdim_q, hdim_v]              = hdims;

    // The non-TDM split pipelines skip the sink tiles in front of a window that starts inside
    // the sink prefix
    if(mask_str == "b:63,0,192" && !ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "sink prefix reaching the window needs the gfx1250 TDM split pipelines";

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        1,  // batch
        4,  // nhead
        -1, // nhead_k
        {1024},
        {1024},
        hdim_q,
        hdim_v,
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff
        {},   // kv_eff
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        def_is_v_rowmajor,
        true,  // lse, the double count moves it
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias, alibi has no split-KV instance under the test filter
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale_str,
        true, // is_rotary_interleaved
        num_splits,
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation, without which this checks nothing
        1, // init_sink
        0, // pack_gqa
        stream_config);
    CHECK_SPLITKV_RESULT(result);
}

// Decode with merged heads: every Q head of a K head has its own sink logit, counted once
// across the splits. A short seqlen_k keeps the sink weight in the softmax large enough for a
// wrong sink to fail validation; 80 keys give split 1 work of its own.
class SplitKvSinkMergedHeads
    : public TestWithParam<std::tuple<std::tuple<int, int>, mode_enum, int, int>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKvSinkMergedHeads);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKvSinkMergedHeads,
                         Combine(SplitKVHDimValues,
                                 Values(mode_enum::batch, mode_enum::group),
                                 Values(16, 80),    // seqlen_k
                                 Values(1, 2, 4))); // num_splits

TEST_P(SplitKvSinkMergedHeads, DataTypeConfig)
{
    auto [hdims, mode, seqlen_k, num_splits] = GetParam();
    auto [hdim_q, hdim_v]                    = hdims;

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        2, // batch
        8, // nhead
        2, // nhead_k
        {1},
        {seqlen_k},
        hdim_q,
        hdim_v,
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff
        {},   // kv_eff
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        def_is_v_rowmajor,
        true,  // lse
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        "0",   // mask
        qscale_str,
        true, // is_rotary_interleaved
        num_splits,
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        1, // init_sink
        0, // pack_gqa
        stream_config);
    CHECK_SPLITKV_RESULT(result);
}

// Both split-KV pipelines seed m at an i_split > 0 lookback; the nwarp one had
// the wrong expression there. It is selected only when seqlen_q fits a single
// 16-row tile, so nothing else in this file reaches it. Codegen emits it for
// RDNA only: on gfx9 these parameters dispatch qr_vr instead, so a pass there
// is not nwarp coverage.
class SplitKvSinkNwarpSeed
    : public TestWithParam<std::tuple<std::tuple<int, int>, std::string, float>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKvSinkNwarpSeed);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKvSinkNwarpSeed,
                         Combine(SplitKVHDimValues,
                                 Values("xb:128", "b:64,0"),
                                 Values(0.f, 30.f))); // plain and soft-cap seed

TEST_P(SplitKvSinkNwarpSeed, DataTypeConfig)
{
    auto [hdims, mask_str, soft_cap] = GetParam();
    auto [hdim_q, hdim_v]            = hdims;

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        1,  // batch
        4,  // nhead
        -1, // nhead_k
        {16},
        {1024},
        hdim_q,
        hdim_v,
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff
        {},   // kv_eff
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        soft_cap,
        def_is_v_rowmajor,
        true,  // lse
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias, alibi has no split-KV instance under the test filter
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale_str,
        true, // is_rotary_interleaved
        4,
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation, without which this checks nothing
        1, // init_sink
        0, // pack_gqa
        stream_config);
    CHECK_SPLITKV_RESULT(result);
}

// Decode over splits without a sink: at most 16 query rows at d128, which on gfx1250 the
// split-KV qr_tdm_pingpong instances take at 16 bits and at fp8bf16 with a per-tensor scale
// (SplitKVDecodeDispatch in test_fmha_fwd_codegen.py checks that dispatch). Key counts that are and
// are not whole tiles, with and without a causal mask; the LSE is what the combine step merges by.
class SplitKvShortQueryDecode : public TestWithParam<std::tuple<int, int, int, std::string>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKvShortQueryDecode);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKvShortQueryDecode,
                         Combine(Values(1, 16),      // seqlen_q
                                 Values(1024, 5000), // seqlen_k
                                 Values(2, 5),       // num_splits
                                 Values("0", "b")));

TEST_P(SplitKvShortQueryDecode, DataTypeConfig)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16, FmhaFwdFp8Bf16>::
                     value)
    {
        auto [seqlen_q, seqlen_k, num_splits, mask_str] = GetParam();

        auto result = fmha_fwd_run<DataTypeConfig>(
            mode_enum::batch,
            2,  // batch
            4,  // nhead
            -1, // nhead_k
            {seqlen_q},
            {seqlen_k},
            128,  // hdim_q
            -1,   // hdim_v
            0,    // seqlen_knew
            {-1}, // seqlen_qpads
            {-1}, // seqlen_kpads
            {},   // q_eff
            {},   // kv_eff
            0,    // rotary_dim
            true, // i_perm
            true, // o_perm
            0,    // scale_s
            0,    // logits_soft_cap
            def_is_v_rowmajor,
            true,  // lse
            0,     // page_block_size
            false, // use_cache_batch_idx
            "n",   // bias
            0.0f,  // p_drop
            0,     // drop_seed
            0,     // drop_offset
            false, // drop_prefs
            mask_str,
            qscale_str,
            true, // is_rotary_interleaved
            num_splits,
            init_method,
            static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
            1, // do_validation
            0, // init_sink
            0, // pack_gqa
            stream_config);
        if(ck_tile::is_gfx125_supported())
            ASSERT_EQ(result, fwd_result::success);
        else
            CHECK_RESULT(result);
    }
}

// Query rows past seqlen_k have no ordinary KV work, so every split takes the
// early exit. The sink still belongs in their softmax denominator, and only
// split 0 is left to publish it, so a wrong ownership gate leaves the final
// LSE at -inf. This passes on develop: it guards against reintroducing that
// misreading, and is not evidence for the double count above.
class SplitKvSinkDroppedSink
    : public TestWithParam<std::tuple<std::tuple<int, int>, int, std::string>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKvSinkDroppedSink);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKvSinkDroppedSink,
                         Combine(SplitKVHDimValues,
                                 Values(2, 4),                   // split-KV only
                                 Values("t:0,0,1", "t:0,0,0"))); // mask sink prefix

TEST_P(SplitKvSinkDroppedSink, DataTypeConfig)
{
    auto [hdims, num_splits, mask_str] = GetParam();
    auto [hdim_q, hdim_v]              = hdims;

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        1,  // batch
        4,  // nhead
        -1, // nhead_k
        {320},
        {64},
        hdim_q,
        hdim_v,
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff
        {},   // kv_eff
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        def_is_v_rowmajor,
        true,  // lse, the whole point of this case
        0,     // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias, alibi has no split-KV instance under the test filter
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        mask_str,
        qscale_str,
        true, // is_rotary_interleaved
        num_splits,
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation, without which this checks nothing
        1, // init_sink
        0, // pack_gqa
        stream_config);
    CHECK_SPLITKV_RESULT(result);
}
#endif // CK_TILE_FMHA_FWD_SPLITKV_API

#if CK_TILE_FMHA_FWD_PAGEDKV_API
TEST(TestCkTileFmhaFwd, PagedKvWithGroupPaddingShouldFail)
{
    auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::group,
        2,
        4,
        -1,
        {80, 100},
        {80, 100},
        64,
        64,
        0,         // seqlen_knew
        {96, 128}, // seqlen_qpads
        {96, 128}, // seqlen_kpads
        {},
        {},
        0,
        true,
        true,
        0,
        0,
        def_is_v_rowmajor,
        def_lse,
        128, // page_block_size triggers pagedkv
        false,
        "n",
        0.0f,
        0,
        0,
        false,
        "0",
        qscale_str,
        true,
        1,
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        0,
        1, // init_sink
        0, // pack_gqa
        stream_config);
    ASSERT_EQ(result, fwd_result::invalid_args);
}
#endif

class HDimPadding
    : public TestWithParam<std::tuple<std::tuple<int, int>,
                                      bool,
                                      bool,
                                      mode_enum,
                                      std::tuple<int, int, int, int, int, int, std::string>>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         HDimPadding,
                         Combine(Values(std::tuple{24, 48},
                                        std::tuple{120, 160},
                                        std::tuple{256, 108},
                                        std::tuple{40, 64}),
                                 Bool(),
                                 IsVRowmajorValues,
                                 ModeValues,
                                 Values(std::tuple{1, 4, 2, 480, -1, -1, "0"},
                                        std::tuple{2, 2, -1, 300, 400, 512, "t:64,64"},
                                        std::tuple{1, 4, 1, 512, 201, 256, "1"},
                                        std::tuple{1, 2, -1, 900, 256, -1, "0"},
                                        std::tuple{2, 1, -1, 256, 256, -1, "1"})));

TEST_P(HDimPadding, DataTypeConfig)
{
    auto [hdims, perm, is_v_rowmajor, mode, dims_mask]                      = GetParam();
    auto [hdim_q, hdim_v]                                                   = hdims;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, seqlen_kpad, mask_str] = dims_mask;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               adjust_hdim(hdim_q),
                                               adjust_hdim(hdim_v),
                                               0,             // seqlen_knew
                                               {-1},          // seqlen_qpads
                                               {seqlen_kpad}, // seqlen_kpads
                                               {},            // q_eff_lens_per_batch
                                               {},            // kv_eff_lens_per_batch
                                               0,             // rotary_dim
                                               perm,          // i_perm
                                               perm,          // o_perm
                                               0,             // scale_s
                                               0,             // logits_soft_cap
                                               is_v_rowmajor, // is_v_rowmajor
                                               def_lse,       // lse
                                               0,             // page_block_size
                                               false,         // use_cache_batch_idx
                                               "n",           // bias_str
                                               0.0f,          // p_drop
                                               0,             // drop_seed
                                               0,             // drop_offset
                                               false,         // drop_prefs
                                               mask_str,      // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

class ElementwiseBias
    : public TestWithParam<std::tuple<std::tuple<int, int>,
                                      bool,
                                      mode_enum,
                                      std::string,
                                      std::tuple<int, int, int, int, int, std::string>>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         ElementwiseBias,
                         Combine(HDimValues,
                                 Bool(), // layout of bias is controlled by i_perm
                                 ModeValues,
                                 Values("e:0", "e:1", "e:2"),
                                 Values(std::tuple{1, 4, 2, 1024, 100, "0"},
                                        std::tuple{3, 2, -1, 128, 256, "2"},
                                        std::tuple{2, 2, -1, 130, 499, "t:50,64"})));

TEST_P(ElementwiseBias, DataTypeConfig)
{
    auto [hdims, i_perm, mode, bias_str, dims_mask]            = GetParam();
    auto [hdim_q, hdim_v]                                      = hdims;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,                 // seqlen_knew
                                               {-1},              // seqlen_qpads
                                               {-1},              // seqlen_kpads
                                               {},                // q_eff_lens_per_batch
                                               {},                // kv_eff_lens_per_batch
                                               0,                 // rotary_dim
                                               i_perm,            // i_perm
                                               false,             // o_perm
                                               0,                 // scale_s
                                               0,                 // logits_soft_cap
                                               def_is_v_rowmajor, // is_v_rowmajor
                                               def_lse,           // lse
                                               0,                 // page_block_size
                                               false,             // use_cache_batch_idx
                                               bias_str,          // bias_str
                                               0.0f,              // p_drop
                                               0,                 // drop_seed
                                               0,                 // drop_offset
                                               false,             // drop_prefs
                                               mask_str,          // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

class Alibi : public TestWithParam<std::tuple<std::tuple<int, int>,
                                              mode_enum,
                                              std::string,
                                              std::tuple<int, int, int, int, int>,
                                              std::string>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         Alibi,
                         Combine(HDimValues,
                                 ModeValues,
                                 Values("a:0", "a:1"),
                                 Values(std::tuple{1, 3, 3, 1024, 1000},
                                        std::tuple{3, 5, 5, 128, 256},
                                        std::tuple{2, 8, 2, 300, 355}),
                                 Values("0", "t", "b", "t:50,64", "b:32,40")));

TEST_P(Alibi, DataTypeConfig)
{
    auto [hdims, mode, bias_str, dims, mask_str]     = GetParam();
    auto [hdim_q, hdim_v]                            = hdims;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k] = dims;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,                 // seqlen_knew
                                               {-1},              // seqlen_qpads
                                               {-1},              // seqlen_kpads
                                               {},                // q_eff_lens_per_batch
                                               {},                // kv_eff_lens_per_batch
                                               0,                 // rotary_dim
                                               true,              // i_perm
                                               true,              // o_perm
                                               0,                 // scale_s
                                               0,                 // logits_soft_cap
                                               def_is_v_rowmajor, // is_v_rowmajor
                                               def_lse,           // lse
                                               0,                 // page_block_size
                                               false,             // use_cache_batch_idx
                                               bias_str,          // bias_str
                                               0.0f,              // p_drop
                                               0,                 // drop_seed
                                               0,                 // drop_offset
                                               false,             // drop_prefs
                                               mask_str,          // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

#if CK_TILE_FMHA_ENABLE_HEAD_GROUPING
TEST(TestCkTileFmhaFwd, AlibiHeadGroupOffset)
{
    constexpr int nhead = 8;
    std::array<float, nhead> slopes{};
    fmha_fwd_traits traits{};
    traits.bias_type = bias_enum::alibi;
    fmha_fwd_args args{};
    args.bias_ptr          = slopes.data();
    args.nhead_stride_bias = 0; // ALiBi still has one FP32 slope per head.

    std::vector<const void*> seen;
    const auto record_bias = [&](const auto&, const auto& group_args, const auto&) {
        seen.push_back(group_args.bias_ptr);
        return 0.0f;
    };
    using ck_tile::bf16_t;
    fmha_fwd_head_grouping::
        run_fwd_head_grouped<bf16_t, bf16_t, bf16_t, bf16_t, bf16_t, float, uint8_t>(
            stream_config, traits, args, nhead, nhead, /*group_size_q=*/2, false, record_bias);

    const std::vector<const void*> expected{&slopes[0], &slopes[2], &slopes[4], &slopes[6]};
    EXPECT_EQ(seen, expected);
}
#endif

class Dropout : public TestWithParam<std::tuple<std::tuple<int, int>,
                                                mode_enum,
                                                float,
                                                std::tuple<uint64_t, uint64_t, bool>,
                                                std::tuple<int, int, int, int, int, std::string>>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         Dropout,
                         Combine(HDimValues,
                                 ModeValues,
                                 Values(0.123f, 0.5f),
                                 Values(std::tuple{10, 123, false},
                                        std::tuple{34534564645, 7876878876864, true}),
                                 Values(std::tuple{2, 4, 2, 280, 512, "0"},
                                        std::tuple{3, 2, 2, 256, 128, "1"},
                                        std::tuple{4, 3, 1, 100, 768, "2"})));

TEST_P(Dropout, DataTypeConfig)
{
    auto [hdims, mode, p_drop, drop_seed_offset_prefs, dims_mask] = GetParam();
    auto [hdim_q, hdim_v]                                         = hdims;
    auto [drop_seed, drop_offset, drop_prefs]                     = drop_seed_offset_prefs;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str]    = dims_mask;

#if CK_TILE_WORKAROUND_ROCM_7_12_FP16_DROPOUT_MISCOMPILE
    if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdFp16>)
    {
        if(hdim_q > 128 && mode == mode_enum::batch)
            GTEST_SKIP() << "Skipped: fp16 dropout d256 batch - compiler bug (ROCm >= 7.12)";
    }
#endif

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,                 // seqlen_knew
                                               {-1},              // seqlen_qpads
                                               {-1},              // seqlen_kpads
                                               {},                // q_eff_lens_per_batch
                                               {},                // kv_eff_lens_per_batch
                                               0,                 // rotary_dim
                                               false,             // i_perm
                                               false,             // o_perm
                                               0,                 // scale_s
                                               0,                 // logits_soft_cap
                                               def_is_v_rowmajor, // is_v_rowmajor
                                               def_lse,           // lse
                                               0,                 // page_block_size
                                               false,             // use_cache_batch_idx
                                               "n",               // bias_str
                                               p_drop,            // p_drop
                                               drop_seed,         // drop_seed
                                               drop_offset,       // drop_offset
                                               drop_prefs,        // drop_prefs
                                               mask_str,          // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

#if CK_TILE_FMHA_FWD_PAGEDKV_API

class PagedKV : public TestWithParam<std::tuple<std::tuple<int, int>,
                                                bool,
                                                bool,
                                                mode_enum,
                                                int,
                                                std::tuple<int, int, int, int, int, std::string>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(PagedKV);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         PagedKV,
                         Combine(SplitKVHDimValues,
                                 Bool(),            // layouts of k and v are controlled by i_perm
                                 IsVRowmajorValues, // layout of v is controlled by is_v_rowmajor
                                 ModeValues,
                                 Values(128, 256),
                                 Values(std::tuple{2, 3, 1, 200, 1024, "0"},
                                        std::tuple{3, 2, -1, 128, 768, "2"},
                                        std::tuple{2, 2, -1, 230, 899, "t:50,64"})));

TEST_P(PagedKV, DataTypeConfig)
{
    auto [hdims, i_perm, is_v_rowmajor, mode, page_block_size, dims_mask] = GetParam();
    auto [hdim_q, hdim_v]                                                 = hdims;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str]            = dims_mask;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,               // seqlen_knew
                                               {-1},            // seqlen_qpads
                                               {-1},            // seqlen_kpads
                                               {},              // q_eff_lens_per_batch
                                               {},              // kv_eff_lens_per_batch
                                               0,               // rotary_dim
                                               i_perm,          // i_perm
                                               false,           // o_perm
                                               0,               // scale_s
                                               0,               // logits_soft_cap
                                               is_v_rowmajor,   // is_v_rowmajor
                                               false,           // lse
                                               page_block_size, // page_block_size
                                               false,           // use_cache_batch_idx
                                               "n",             // bias_str
                                               0.0f,            // p_drop
                                               0,               // drop_seed
                                               0,               // drop_offset
                                               false,           // drop_prefs
                                               mask_str,        // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

#endif // CK_TILE_FMHA_FWD_PAGEDKV_API

#if CK_TILE_FMHA_FWD_SPLITKV_API

class SplitKV : public TestWithParam<std::tuple<std::tuple<int, int>,
                                                bool,
                                                bool,
                                                std::tuple<mode_enum, bool>,
                                                int,
                                                std::tuple<int, int, int, int, int, std::string>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKV);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKV,
                         Combine(SplitKVHDimValues,
                                 Bool(),            // layouts of k and v are controlled by i_perm
                                 IsVRowmajorValues, // layout of v is controlled by is_v_rowmajor
                                 Values(std::tuple{mode_enum::batch, false},
                                        std::tuple{mode_enum::batch, true},
                                        std::tuple{mode_enum::group, false}),
                                 Values(3, 4),
                                 Values(std::tuple{4, 3, 1, 200, 1024, "0"},
                                        std::tuple{2, 2, -1, 512, 2000, "0"},
                                        std::tuple{2, 8, 2, 1, 1024, "0"},
                                        std::tuple{2, 8, 2, 1, 1024, "b:127,0"},
                                        std::tuple{3, 2, -1, 230, 899, "t:128,128"})));

TEST_P(SplitKV, DataTypeConfig)
{
    auto [hdims, i_perm, is_v_rowmajor, mode_use_cache_batch_idx, num_splits, dims_mask] =
        GetParam();
    auto [hdim_q, hdim_v]                                      = hdims;
    auto [mode, use_cache_batch_idx]                           = mode_use_cache_batch_idx;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,                   // seqlen_knew
                                               {-1},                // seqlen_qpads
                                               {-1},                // seqlen_kpads
                                               {},                  // q_eff_lens_per_batch
                                               {},                  // kv_eff_lens_per_batch
                                               0,                   // rotary_dim
                                               i_perm,              // i_perm
                                               false,               // o_perm
                                               0,                   // scale_s
                                               0,                   // logits_soft_cap
                                               is_v_rowmajor,       // is_v_rowmajor
                                               def_lse,             // lse
                                               0,                   // page_block_size
                                               use_cache_batch_idx, // use_cache_batch_idx
                                               "n",                 // bias_str
                                               0.0f,                // p_drop
                                               0,                   // drop_seed
                                               0,                   // drop_offset
                                               false,               // drop_prefs
                                               mask_str,            // mask_str
                                               qscale_str,
                                               true,       // is_rotary_interleaved
                                               num_splits, // num_splits
                                               COMMON_ARGS);
    CHECK_SPLITKV_RESULT(result);
}

// Paged split-kv. Kept apart from the SplitKV matrix above so that adding a
// page_block_size axis does not multiply out every existing combination.
// The cases below are the ones that stress what paging adds on top of a split:
// a split start that is not kN0 aligned in the non-TDM pipelines (num_splits
// 3/5/8 against these seqlen_k), page crossings, a partial last page, and a page
// larger than kN0.
class PagedSplitKV
    : public TestWithParam<std::tuple<std::tuple<int, int>,
                                      mode_enum,
                                      int,
                                      int,
                                      std::tuple<int, int, int, int, int, std::string>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(PagedSplitKV);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         PagedSplitKV,
                         Combine(SplitKVHDimValues,
                                 Values(mode_enum::batch, mode_enum::group),
                                 Values(128, 256), // page_block_size
                                 Values(3, 5, 8),  // num_splits
                                 Values(std::tuple{2, 8, 2, 1, 4096, "0"},
                                        std::tuple{2, 8, -1, 1, 1000, "0"},
                                        std::tuple{1, 4, -1, 1, 300, "0"},
                                        std::tuple{2, 4, -1, 128, 1024, "t:128,128"})));

TEST_P(PagedSplitKV, DataTypeConfig)
{
    auto [hdims, mode, page_block_size, num_splits, dims_mask] = GetParam();
    auto [hdim_q, hdim_v]                                      = hdims;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,     // seqlen_knew
                                               {-1},  // seqlen_qpads
                                               {-1},  // seqlen_kpads
                                               {},    // q_eff_lens_per_batch
                                               {},    // kv_eff_lens_per_batch
                                               0,     // rotary_dim
                                               true,  // i_perm
                                               false, // o_perm
                                               0,     // scale_s
                                               0,     // logits_soft_cap
                                               def_is_v_rowmajor,
                                               def_lse,         // lse
                                               page_block_size, // page_block_size
                                               false,           // use_cache_batch_idx
                                               "n",             // bias_str
                                               0.0f,            // p_drop
                                               0,               // drop_seed
                                               0,               // drop_offset
                                               false,           // drop_prefs
                                               mask_str,        // mask_str
                                               qscale_str,
                                               true,       // is_rotary_interleaved
                                               num_splits, // num_splits
                                               COMMON_ARGS);
    CHECK_SPLITKV_RESULT(result);
}

// Paged split-kv over both K/V layouts. `PagedSplitKV` above keeps i_perm
// fixed; this suite adds that axis. Pages stay at 128 and above, like
// `PagedKV`: smaller pages need the cross-page merge that only the gfx1100
// tile carries, and test_fmha_fwd_splitkv_gfx1100.cpp covers those.
class PagedSplitKVLayout
    : public TestWithParam<std::tuple<std::tuple<int, int>,
                                      bool,
                                      mode_enum,
                                      int,
                                      std::tuple<int, int, int, int, int, std::string>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(PagedSplitKVLayout);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         PagedSplitKVLayout,
                         Combine(SplitKVHDimValues,
                                 Bool(), // layouts of k and v controlled by i_perm
                                 ModeValues,
                                 Values(128, 256), // page_block_size
                                 Values(std::tuple{2, 3, 1, 200, 1024, "0"},
                                        std::tuple{2, 2, -1, 128, 2000, "t:128,128"})));

TEST_P(PagedSplitKVLayout, DataTypeConfig)
{
    auto [hdims, i_perm, mode, page_block_size, dims_mask]     = GetParam();
    auto [hdim_q, hdim_v]                                      = hdims;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               0,                 // seqlen_knew
                                               {-1},              // seqlen_qpads
                                               {-1},              // seqlen_kpads
                                               {},                // q_eff_lens_per_batch
                                               {},                // kv_eff_lens_per_batch
                                               0,                 // rotary_dim
                                               i_perm,            // i_perm
                                               false,             // o_perm
                                               0,                 // scale_s
                                               0,                 // logits_soft_cap
                                               def_is_v_rowmajor, // is_v_rowmajor
                                               def_lse,           // lse
                                               page_block_size,   // page_block_size
                                               false,             // use_cache_batch_idx
                                               "n",               // bias_str
                                               0.0f,              // p_drop
                                               0,                 // drop_seed
                                               0,                 // drop_offset
                                               false,             // drop_prefs
                                               mask_str,          // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               3,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

// gfx125 merges the q heads of a GQA group when seqlen_q is 1. With b:127,0 the four splits share
// the three KV tiles of the window, so the last one is empty, and the window starts inside a tile,
// so the per-element mask runs on the merged rows; t:127,127 takes the top-left window. 16 and 17
// merged rows fall on both sides of the d128 switch from the 16-row tile to the 64-row tile.
class SplitKVMaskedMergedHeads
    : public TestWithParam<
          std::
              tuple<bool, std::tuple<int, int>, std::tuple<int, int>, mode_enum, std::string, bool>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVMaskedMergedHeads);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVMaskedMergedHeads,
                         Combine(EnableTestIf(std::is_same_v<DataTypeConfig, FmhaFwdFp16> ||
                                              std::is_same_v<DataTypeConfig, FmhaFwdBf16>),
                                 Values(std::tuple{64, -1}, std::tuple{128, -1}),
                                 Values(std::tuple{64, 8}, std::tuple{16, 1}, std::tuple{17, 1}),
                                 Values(mode_enum::batch, mode_enum::group),
                                 Values("b:127,0", "t:127,127"),
                                 Bool())); // lse

TEST_P(SplitKVMaskedMergedHeads, DataTypeConfig)
{
    auto [_, hdims, nheads, mode, mask_str, lse] = GetParam();
    auto [hdim_q, hdim_v]                        = hdims;
    auto [nhead, nhead_k]                        = nheads;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               2, // batch
                                               nhead,
                                               nhead_k,
                                               {1},
                                               {1001},
                                               hdim_q,
                                               hdim_v,
                                               0,                 // seqlen_knew
                                               {-1},              // seqlen_qpads
                                               {-1},              // seqlen_kpads
                                               {},                // q_eff_lens_per_batch
                                               {},                // kv_eff_lens_per_batch
                                               0,                 // rotary_dim
                                               true,              // i_perm
                                               true,              // o_perm
                                               0,                 // scale_s
                                               0,                 // logits_soft_cap
                                               def_is_v_rowmajor, // is_v_rowmajor
                                               lse,               // lse
                                               0,                 // page_block_size
                                               false,             // use_cache_batch_idx
                                               "n",               // bias_str
                                               0.0f,              // p_drop
                                               0,                 // drop_seed
                                               0,                 // drop_offset
                                               false,             // drop_prefs
                                               mask_str,
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               4,    // num_splits
                                               COMMON_ARGS);
    CHECK_SPLITKV_RESULT(result);
}

// fp8 decode with per-tensor descales on the gfx125 split-KV pingpong pipeline, the only fp8 split
// instances: one 16-row tile of Q heads (packed without a mask, merged with one), a partial last
// K tile (1000), and empty splits (16 keys over 8 splits).
class SplitKVFp8PerTensor : public TestWithParam<std::tuple<bool, int, std::string, int, bool>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVFp8PerTensor);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVFp8PerTensor,
                         Combine(EnableTestIf(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>),
                                 Values(16, 1000, 1024), // seqlen_k
                                 Values("0", "b:127,0"),
                                 Values(3, 8), // num_splits
                                 Bool()));     // lse

TEST_P(SplitKVFp8PerTensor, DataTypeConfig)
{
    auto [_, seqlen_k, mask_str, num_splits, lse] = GetParam();
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "fp8 split-kv instances exist only on gfx1250";

    auto result = fmha_fwd_run<DataTypeConfig>(mode_enum::batch,
                                               2,  // batch
                                               16, // nhead
                                               1,  // nhead_k
                                               {1},
                                               {seqlen_k},
                                               128,
                                               128,
                                               0,     // seqlen_knew
                                               {-1},  // seqlen_qpads
                                               {-1},  // seqlen_kpads
                                               {},    // q_eff_lens_per_batch
                                               {},    // kv_eff_lens_per_batch
                                               0,     // rotary_dim
                                               true,  // i_perm
                                               true,  // o_perm
                                               0,     // scale_s
                                               0,     // logits_soft_cap
                                               true,  // is_v_rowmajor
                                               lse,   // lse
                                               0,     // page_block_size
                                               false, // use_cache_batch_idx
                                               "n",   // bias_str
                                               0.0f,  // p_drop
                                               0,     // drop_seed
                                               0,     // drop_offset
                                               false, // drop_prefs
                                               mask_str,
                                               "pt",
                                               true, // is_rotary_interleaved
                                               num_splits,
                                               COMMON_ARGS);
    ASSERT_EQ(result, fwd_result::success);
}

// Vectorized paged fp8 KV (kv_layout=vectorized, sglang's vectorized shuffle) on the gfx1250
// split-KV pingpong tile: page 64, a 1152 wide block table whose spare entries name a NaN page, NaN
// (or finite) slots past every sequence's end, one length per sequence.
constexpr ck_tile::index_t kSglangBlockTableWidth = 1152;

struct VectorizedKVCase
{
    std::string name;
    int batch;
    int nhead_k;
    std::vector<int> seqlen_k; // one per sequence
    int num_splits;
    std::string mask;
    fmha_fwd_kv_options kv{"vectorized", "", kSglangBlockTableWidth};
    int pack_gqa = 1;
    bool lse     = true;
    int rerun    = 0; // reruns on NaN outputs and workspace, each bitwise equal to the first
    int nhead    = 16;
    // the splits a workgroup cluster combines in the split kernel, 0 for the combine kernel;
    // -1: not checked
    int cluster_splits = -1;
    // the splits the launch takes, when not num_splits; -1: not checked
    int splits_taken = -1;
};

// The cluster_splits the api printed for the first launch; -1 without one.
static int PrintedClusterSplits(const std::string& out)
{
    const std::string key = "cluster_splits:";
    const auto pos        = out.find(key);
    return pos == std::string::npos ? -1 : std::atoi(out.c_str() + pos + key.size());
}

// The M of the "cluster_splits:N of M" the api printed for the first launch; -1 without one.
static int PrintedSplitsTaken(const std::string& out)
{
    const std::string key = " of ";
    const auto pos        = out.find(key, out.find("cluster_splits:"));
    return pos == std::string::npos ? -1 : std::atoi(out.c_str() + pos + key.size());
}

// Whether the device takes a full cluster, which the expected cluster_splits assume.
static bool HasFullCluster()
{
    return ck_tile::kMaxClusterWorkgroups <= ck_tile::get_max_cluster_size();
}

static VectorizedKVCase VectorizedKV(std::string name,
                                     int batch,
                                     int nhead_k,
                                     std::vector<int> seqlen_k,
                                     int num_splits,
                                     std::string mask)
{
    return VectorizedKVCase{
        std::move(name), batch, nhead_k, std::move(seqlen_k), num_splits, std::move(mask)};
}

template <typename Case, typename Edit>
static Case With(Case c, Edit&& edit)
{
    edit(c);
    return c;
}

static std::vector<VectorizedKVCase> VectorizedKVCases()
{
    const std::string no_mask = "0";
    const std::string swa     = "b:2047,0"; // gpt-oss sliding window
    const std::string causal  = "b";
    const std::vector<int> b4 = {1, 65, 2048, 9000};
    std::vector<int> b32(32);
    std::mt19937 gen(20261120);
    std::uniform_int_distribution<int> seqlen_k(1, 9000);
    for(auto& s : b32)
        s = seqlen_k(gen);
    const auto finite_tail = [](auto& c) { c.kv.tail_fill = "finite"; };
    const auto fault       = [](auto& c) { c.kv.bt_fill = "fault"; };
    const auto diff_linear = [](auto& c) { c.kv.diff_linear = true; };
    const auto clusters    = [](int n) { return [n](auto& c) { c.cluster_splits = n; }; };
    return {
        // one sequence: 129 over 3 splits ends a split inside the last page, 2080 ends a tile at
        // 32 keys, 3000 starts the window mid page, ctx 1 over 32 splits leaves 31 empty
        VectorizedKV("ctx1_ns1", 1, 1, {1}, 1, no_mask),
        VectorizedKV("ctx63_ns2_swa", 1, 1, {63}, 2, swa),
        VectorizedKV("ctx64_ns3", 1, 1, {64}, 3, no_mask),
        VectorizedKV("ctx65_ns1", 1, 1, {65}, 1, no_mask),
        VectorizedKV("ctx127_ns2_swa", 1, 1, {127}, 2, swa),
        VectorizedKV("ctx129_ns3", 1, 1, {129}, 3, no_mask),
        VectorizedKV("ctx1000_ns7_swa", 1, 1, {1000}, 7, swa),
        VectorizedKV("ctx2049_ns8_swa", 1, 1, {2049}, 8, swa),
        VectorizedKV("ctx2080_ns3", 1, 1, {2080}, 3, no_mask),
        With(VectorizedKV("ctx3000_ns16_swa", 1, 1, {3000}, 16, swa), clusters(16)),
        With(VectorizedKV("ctx8191_ns32", 1, 1, {8191}, 32, no_mask), clusters(0)),
        VectorizedKV("ctx1_ns32", 1, 1, {1}, 32, no_mask),
        VectorizedKV("ctx8191_ns0", 1, 1, {8191}, 0, no_mask), // the runner's split heuristic
        // finite slots past the end: only the S mask keeps them out
        With(VectorizedKV("ctx65_ns3_finite", 1, 1, {65}, 3, no_mask), finite_tail),
        With(VectorizedKV("ctx3000_ns8_swa_finite", 1, 1, {3000}, 8, swa), finite_tail),
        // batches, a length per sequence; ctx 0 between two others, ctx 1 reads table[0]
        VectorizedKV("b4_ns8", 4, 1, b4, 8, no_mask),
        VectorizedKV("b4_ns3_swa", 4, 1, b4, 3, swa),
        With(VectorizedKV("b32_ns16", 32, 1, b32, 16, swa), clusters(16)),
        VectorizedKV("hk2_ns3", 2, 2, {65, 129}, 3, no_mask),
        VectorizedKV("hk2_ns8_swa", 2, 2, {2049, 3000}, 8, swa),
        VectorizedKV("ctx0_mixed_ns4", 3, 1, {70, 0, 1}, 4, no_mask),
        // args.seqlen_k apart from the device lengths; a replay with longer lengths on the same
        // workspace first, which reads the slots past s_k (finite here)
        With(VectorizedKV("b4_host_sk1", 4, 1, b4, 8, no_mask),
             [](auto& c) { c.kv.host_seqlen_k = 1; }),
        With(VectorizedKV("warm_b2_ns8", 2, 1, {65, 3000}, 8, swa),
             [](auto& c) {
                 c.kv.warm_seqlen_k = {4000, 9000};
                 c.kv.tail_fill     = "finite";
                 c.rerun            = 2;
             }),
        // spare entries name a page outside the pool
        With(VectorizedKV("fault_ctx0_mixed", 3, 1, {70, 0, 1}, 4, no_mask), fault),
        With(VectorizedKV("fault_ctx65_ns1", 1, 1, {65}, 1, no_mask), fault),
        // packed Q heads off, LSE off
        With(VectorizedKV("ctx1000_ns3_nopack", 1, 1, {1000}, 3, no_mask),
             [](auto& c) { c.pack_gqa = 0; }),
        With(VectorizedKV("ctx1000_ns3_nolse", 1, 1, {1000}, 3, no_mask),
             [](auto& c) { c.lse = false; }),
        // equal to the linear split kernel on the same bytes, up to the rounding of P
        With(VectorizedKV("diff_ctx129_ns3", 1, 1, {129}, 3, no_mask), diff_linear),
        With(VectorizedKV("diff_b4_ns8_swa", 4, 1, b4, 8, swa), diff_linear),
        With(VectorizedKV("diff_hk2_ns3", 2, 2, {2049, 3000}, 3, no_mask), diff_linear),
        // splits of three to seven tiles run the wave-split loop with one trip or two a warp;
        // with three tiles a warp has none
        VectorizedKV("ctx192_ns1", 1, 1, {192}, 1, no_mask),
        VectorizedKV("ctx385_ns2_swa", 2, 1, {385, 200}, 2, swa),
        VectorizedKV("ctx448_ns1", 1, 1, {448}, 1, no_mask),
        With(VectorizedKV("diff_ctx192_ns1", 1, 1, {192}, 1, no_mask), diff_linear),
        With(VectorizedKV("diff_b2_ctx256_ns1_swa", 2, 1, {256, 130}, 1, swa), diff_linear),
        // More splits than a cluster holds, with a mask (the Q heads are packed without one, and
        // the combine kernel runs): several clusters a tile combine in the split kernel. The
        // reruns take the counters the launch before left.
        With(VectorizedKV("ctx9000_ns32_causal", 1, 1, {9000}, 32, causal),
             [](auto& c) {
                 c.cluster_splits = 16;
                 c.rerun          = 2;
             }),
        With(VectorizedKV("ctx9000_ns128_causal", 1, 1, {9000}, 128, causal), clusters(16)),
        // one q head a kv head is a head group of one row, combined in the kernel as well
        With(VectorizedKV("hk16_ns16_causal", 2, 16, {3000, 700}, 16, causal), clusters(16)),
        // 25 splits: no cluster size divides them, so the launch takes 24, as 2 x 12
        With(VectorizedKV("ctx9000_ns25_causal", 1, 1, {9000}, 25, causal),
             [](auto& c) {
                 c.cluster_splits = 12;
                 c.splits_taken   = 24;
             }),
        With(VectorizedKV("b2_gqa32_ns64_causal", 2, 1, {5000, 3000}, 64, causal),
             [](auto& c) {
                 c.cluster_splits = 16;
                 c.nhead          = 32;
             }),
        // one split without an LSE output writes the output itself
        With(VectorizedKV("b2_ctx150_ns1_swa_nolse", 2, 1, {150, 64}, 1, swa),
             [](auto& c) {
                 c.cluster_splits = 1;
                 c.lse            = false;
             }),
        // head groups over one 16-row tile: several m tiles a kv head, the last one partial
        // for 34 and 40 heads; 32 splits of 9000 keys take two clusters a tile
        With(VectorizedKV("gqa32_ns3", 2, 1, {65, 3000}, 3, no_mask),
             [](auto& c) { c.nhead = 32; }),
        With(VectorizedKV("gqa48_ns16_swa", 3, 1, {1000, 77, 3}, 16, swa),
             [](auto& c) { c.nhead = 48; }),
        With(VectorizedKV("gqa40_ns1", 2, 1, {65, 200}, 1, no_mask), [](auto& c) { c.nhead = 40; }),
        With(VectorizedKV("gqa64_hk2_ns32_causal", 1, 2, {9000}, 32, causal),
             [](auto& c) {
                 c.cluster_splits = 16;
                 c.nhead          = 128;
             }),
        With(VectorizedKV("gqa34_hk2_ns0_swa", 2, 2, {5000, 9000}, 0, swa),
             [](auto& c) { c.nhead = 68; }),
    };
}

class SplitKVVectorizedKV : public TestWithParam<VectorizedKVCase>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVVectorizedKV);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVVectorizedKV,
                         ValuesIn(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>
                                      ? VectorizedKVCases()
                                      : std::vector<VectorizedKVCase>{}),
                         [](const auto& test_info) { return test_info.param.name; });

TEST_P(SplitKVVectorizedKV, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "the vectorized paged split-kv instances exist only on gfx1250";
    const VectorizedKVCase& c = GetParam();

    // stream_config.log_level_ 1 has the api print the kernel names
    testing::internal::CaptureStdout();
    const auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        c.batch,
        c.nhead,
        c.nhead_k,
        {1},
        c.seqlen_k,
        128,
        128,
        0,     // seqlen_knew
        {-1},  // seqlen_qpads
        {-1},  // seqlen_kpads
        {},    // q_eff_lens_per_batch
        {},    // kv_eff_lens_per_batch
        0,     // rotary_dim
        true,  // i_perm
        true,  // o_perm
        0,     // scale_s
        0,     // logits_soft_cap
        true,  // is_v_rowmajor
        c.lse, // lse
        64,    // page_block_size
        false, // use_cache_batch_idx
        "n",   // bias_str
        0.0f,  // p_drop
        0,     // drop_seed
        0,     // drop_offset
        false, // drop_prefs
        c.mask,
        "pt",
        true, // is_rotary_interleaved
        c.num_splits,
        "3",
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        0, // init_sink
        c.pack_gqa,
        stream_config,
        std::nullopt,
        nullptr,
        false, // store_max_logits
        c.kv,
        // every case is also replayed from a HIP graph of a few calls: the splits of a tile are
        // a workgroup cluster, which the capture has to keep
        fmha_fwd_splitkv_options{c.rerun, 4});
    const std::string out = testing::internal::GetCapturedStdout();
    ASSERT_EQ(result, fwd_result::success) << out;
    // the vectorized instance ran, through the split-kv api even with one split
    EXPECT_NE(out.find("_b16x64x128x128x64x128_"), std::string::npos) << out;
    EXPECT_NE(out.find("_pagedkv_nsink_pertensor_vectorized"), std::string::npos) << out;
    if(0 <= c.cluster_splits && HasFullCluster())
        EXPECT_EQ(PrintedClusterSplits(out), c.cluster_splits) << out;
    if(0 <= c.splits_taken && HasFullCluster())
        EXPECT_EQ(PrintedSplitsTaken(out), c.splits_taken) << out;
    if(c.kv.diff_linear)
    {
        EXPECT_NE(out.find("_npagedkv_nsink_pertensor, "), std::string::npos) << out;
        // equal, or up to the rounding of P: the paged instances take a main loop of their own
        EXPECT_TRUE(out.find("vectorized_diff:same") != std::string::npos ||
                    out.find("vectorized_diff:close") != std::string::npos)
            << out;
    }
}

// The lookup one page past a sequence (the K of the trip after its last) must stay on the last
// page, since sglang's row entries past a sequence may hold stale ids of other requests. An empty
// sequence has no page to clamp to (table_index(0, 0) is -1): the pipeline leaves before its
// first lookup.
TEST(TestCkTileFmhaFwd, SplitKVVectorizedKVNavigatorClamp)
{
    constexpr ck_tile::index_t kPage       = 64;
    constexpr ck_tile::index_t kHdim       = 128;
    constexpr ck_tile::index_t kPageStride = 2 * kPage * kHdim; // two kv heads per page
    using Nav = ck_tile::VectorizedKVPageNavigator<ck_tile::fp8_t, ck_tile::fp8_t, kPage, kHdim>;
    static_assert(Nav::table_index(0, 1) == 0 && Nav::table_index(1, 1) == 0 &&
                  Nav::table_index(3, 3) == 2);
    constexpr int32_t kStalePage = 0x7fffffff;
    for(const ck_tile::index_t num_pages : {1, 2, 3, 18})
    {
        // the sequence's pages, then entries it does not own
        std::vector<int32_t> row(num_pages + 3, kStalePage);
        for(ck_tile::index_t j = 0; j < num_pages; ++j)
            row[j] = 100 + 7 * j;
        const Nav nav{row.data(), num_pages, nullptr, nullptr, kPageStride};
        for(ck_tile::index_t i = 0; i < num_pages + 3; ++i)
        {
            const ck_tile::index_t last = std::min(i, num_pages - 1);
            EXPECT_EQ(Nav::table_index(i, num_pages), last) << num_pages << " pages, page " << i;
            EXPECT_EQ(nav.page_id(i), row[last]) << num_pages << " pages, page " << i;
        }
        // the offset K and V share is taken in 64 bits
        EXPECT_EQ(nav.page_offset(kStalePage),
                  static_cast<ck_tile::long_index_t>(kStalePage) * kPageStride);
    }
}

// Direct fmha_fwd_splitkv() calls on a valid vectorized decode (1 sequence of 64 keys, 16 Q heads
// over 1 K head, one split). SplitKVVectorizedKVReject changes one field the api must refuse; the
// accepted case shows the refusals are not an api that refuses everything.
struct VectorizedKVApi
{
    std::vector<std::unique_ptr<ck_tile::DeviceMem>> buffers;
    fmha_fwd_splitkv_traits traits{};
    fmha_fwd_splitkv_args args{};
};

static VectorizedKVApi MakeVectorizedKVApi()
{
    using TypeConfig                    = FmhaFwdTypeConfig<FmhaFwdFp8Bf16>;
    constexpr ck_tile::index_t kNheadQ  = 16;
    constexpr ck_tile::index_t kHdim    = 128;
    constexpr ck_tile::index_t kPage    = 64;
    constexpr ck_tile::index_t kSeqlenK = kPage;

    VectorizedKVApi api;
    // a zeroed device buffer, filled from host when given
    const auto device_buffer = [&](std::size_t bytes, const void* host = nullptr) {
        api.buffers.push_back(std::make_unique<ck_tile::DeviceMem>(bytes));
        api.buffers.back()->SetZero();
        if(host != nullptr)
            api.buffers.back()->ToDevice(host);
        return api.buffers.back()->GetDeviceBuffer();
    };
    const int32_t block_table[1] = {0};
    const int32_t seqlen_k[1]    = {kSeqlenK};
    const float descale[3]       = {1.f, 1.f, 1.f}; // q, k, v
    const mask_info mask         = mask_info::decode("0", 1, kSeqlenK);

    auto& t               = api.traits;
    t.hdim_q              = kHdim;
    t.hdim_v              = kHdim;
    t.data_type           = "fp8bf16";
    t.is_group_mode       = false;
    t.is_v_rowmajor       = true;
    t.has_logits_soft_cap = false;
    t.mask_type           = mask.type;
    t.bias_type           = bias_enum::no_bias;
    t.has_lse             = true;
    t.qscale_type         = quant_scale_enum::pertensor;
    t.kv_memory_layout    = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT;

    auto& a = api.args;
    a.q_ptr = device_buffer(kNheadQ * kHdim * sizeof(TypeConfig::QDataType));
    // one zero page, for K and V
    a.k_ptr                    = device_buffer(kPage * kHdim * sizeof(TypeConfig::KDataType));
    a.v_ptr                    = a.k_ptr;
    a.lse_acc_ptr              = device_buffer(kNheadQ * sizeof(TypeConfig::LSEDataType));
    a.o_acc_ptr                = device_buffer(kNheadQ * kHdim * sizeof(TypeConfig::OaccDataType));
    a.lse_ptr                  = device_buffer(kNheadQ * sizeof(TypeConfig::LSEDataType));
    a.o_ptr                    = device_buffer(kNheadQ * kHdim * sizeof(TypeConfig::ODataType));
    a.block_table_ptr          = device_buffer(sizeof(block_table), block_table);
    a.batch_stride_block_table = 1;
    a.page_block_size          = kPage;
    a.seqlen_k_ptr             = device_buffer(sizeof(seqlen_k), seqlen_k);
    const auto* descale_dev    = static_cast<const float*>(device_buffer(sizeof(descale), descale));
    a.q_descale_ptr            = descale_dev;
    a.k_descale_ptr            = descale_dev + 1;
    a.v_descale_ptr            = descale_dev + 2;

    a.batch        = 1;
    a.seqlen_q     = 1;
    a.max_seqlen_q = 1;
    a.seqlen_k     = kSeqlenK;
    a.hdim_q       = kHdim;
    a.hdim_v       = kHdim;
    a.nhead_q      = kNheadQ;
    a.nhead_k      = 1;
    a.num_splits   = 1;
    a.scale_s      = 1.f / std::sqrt(static_cast<float>(kHdim));
    a.scale_p      = 1.f;
    a.scale_o      = 1.f;

    a.stride_q     = kHdim;
    a.stride_k     = kHdim;
    a.stride_v     = kHdim;
    a.stride_o_acc = kHdim;
    a.stride_o     = kHdim;
    // K and V: the nhead / batch strides are the vectorized pool's head / page strides
    a.nhead_stride_q       = kHdim;
    a.nhead_stride_k       = kPage * kHdim;
    a.nhead_stride_v       = kPage * kHdim;
    a.nhead_stride_lse     = 1;
    a.nhead_stride_lse_acc = 1;
    a.nhead_stride_o_acc   = kHdim;
    a.nhead_stride_o       = kHdim;
    a.batch_stride_q       = kNheadQ * kHdim;
    a.batch_stride_k       = kPage * kHdim;
    a.batch_stride_v       = kPage * kHdim;
    a.batch_stride_lse     = kNheadQ;
    a.batch_stride_lse_acc = kNheadQ;
    a.batch_stride_o_acc   = kNheadQ * kHdim;
    a.batch_stride_o       = kNheadQ * kHdim;
    a.split_stride_lse_acc = 1;
    a.split_stride_o_acc   = kHdim;

    a.window_size_left  = mask.left;
    a.window_size_right = mask.right;
    a.sink_size         = mask.sink;
    a.mask_type         = static_cast<ck_tile::index_t>(mask.type);
    return api;
}

TEST(TestCkTileFmhaFwd, SplitKVVectorizedKVApiAccepts)
{
    if(!std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16> || !ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "the vectorized paged split-kv instances exist only for fp8bf16 on gfx1250";
    auto api = MakeVectorizedKVApi();
    testing::internal::CaptureStdout();
    const float rc =
        fmha_fwd_splitkv(api.traits, api.args, ck_tile::stream_config{nullptr, false, 1});
    const std::string out = testing::internal::GetCapturedStdout();
    HIP_CHECK_ERROR(hipDeviceSynchronize());
    ASSERT_GE(rc, 0) << out;
    EXPECT_NE(out.find("_pertensor_vectorized"), std::string::npos) << out;
}

struct VectorizedKVRejectCase
{
    const char* name;
    void (*edit)(fmha_fwd_splitkv_traits&, fmha_fwd_splitkv_args&);
};

static std::vector<VectorizedKVRejectCase> VectorizedKVRejectCases()
{
    using Layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum;
    // R1 - R11 break one precondition of the vectorized api, R12 one dispatch condition of its
    // instances, R14 leaves out a descale the kernel would read
    return {
        {"R1_fp16", [](auto& traits, auto&) { traits.data_type = "fp16"; }},
        {"R2_hdim64",
         [](auto& traits, auto& args) {
             traits.hdim_q = 64;
             traits.hdim_v = 64;
             args.hdim_q   = 64;
             args.hdim_v   = 64;
         }},
        {"R3_group", [](auto& traits, auto&) { traits.is_group_mode = true; }},
        {"R4_sink", [](auto& traits, auto&) { traits.has_sink = true; }},
        {"R5_no_scale",
         [](auto& traits, auto&) { traits.qscale_type = quant_scale_enum::no_scale; }},
        {"R6_no_table", [](auto&, auto& args) { args.block_table_ptr = nullptr; }},
        {"R7_gappy", [](auto&, auto& args) { args.is_gappy = true; }},
        {"R8_no_seqlen_k_ptr", [](auto&, auto& args) { args.seqlen_k_ptr = nullptr; }},
        {"R9_page128", [](auto&, auto& args) { args.page_block_size = 128; }},
        {"R10_batch_stride_v", [](auto&, auto& args) { args.batch_stride_v += 1; }},
        {"R11_nhead_stride_v", [](auto&, auto& args) { args.nhead_stride_v += 1; }},
        {"R12_logits", [](auto& traits, auto&) { traits.has_logits_soft_cap = true; }},
        {"R12_bias", [](auto& traits, auto&) { traits.bias_type = bias_enum::elementwise_bias; }},
        {"R12_squant", [](auto& traits, auto&) { traits.do_fp8_static_quant = true; }},
        {"R12_col_v", [](auto& traits, auto&) { traits.is_v_rowmajor = false; }},
        // a linear request on a page-64 table finds no vectorized kernel either
        {"R13_linear",
         [](auto& traits, auto&) { traits.kv_memory_layout = Layout::LINEAR_LAYOUT; }},
        {"R14_no_v_descale", [](auto&, auto& args) { args.v_descale_ptr = nullptr; }},
    };
}

class SplitKVVectorizedKVReject : public TestWithParam<VectorizedKVRejectCase>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVVectorizedKVReject);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVVectorizedKVReject,
                         ValuesIn(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>
                                      ? VectorizedKVRejectCases()
                                      : std::vector<VectorizedKVRejectCase>{}),
                         [](const auto& test_info) { return std::string(test_info.param.name); });

TEST_P(SplitKVVectorizedKVReject, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "the vectorized paged split-kv instances exist only on gfx1250";
    auto api = MakeVectorizedKVApi();
    GetParam().edit(api.traits, api.args);
    testing::internal::CaptureStdout();
    const float rc =
        fmha_fwd_splitkv(api.traits, api.args, ck_tile::stream_config{nullptr, false, 1});
    const std::string out = testing::internal::GetCapturedStdout();
    HIP_CHECK_ERROR(hipDeviceSynchronize());
    // R13 may find a linear paged instance, but never the vectorized one
    if(std::string_view{GetParam().name} == "R13_linear" && 0 <= rc)
        EXPECT_EQ(out.find("_vectorized"), std::string::npos) << out;
    else
        EXPECT_LT(rc, 0) << out;
}

// qscale=dynq on the gfx1250 split-kv pingpong tile: bf16 Q, quantized per row in the kernel, on
// linear and vectorized K/V. A representative part of the matrix the runner runs with -qscale=dynq.
struct DynQCase
{
    std::string name;
    int batch;
    int nhead_k;
    std::vector<int> seqlen_k; // vectorized: one per sequence
    int num_splits;
    std::string mask;
    bool vectorized;
    fmha_fwd_dynq_options dynq{};
    bool lse           = true;
    float p_drop       = 0.0f;
    int cluster_splits = -1; // see VectorizedKVCase
};

static DynQCase DynQ(std::string name,
                     int batch,
                     int nhead_k,
                     std::vector<int> seqlen_k,
                     int num_splits,
                     std::string mask,
                     bool vectorized)
{
    return DynQCase{std::move(name),
                    batch,
                    nhead_k,
                    std::move(seqlen_k),
                    num_splits,
                    std::move(mask),
                    vectorized};
}

static std::vector<DynQCase> DynQCases()
{
    const std::string no_mask = "0";
    const std::string swa     = "b:2047,0"; // gpt-oss sliding window
    const auto q_fill = [](std::string fill) { return [fill](auto& c) { c.dynq.q_fill = fill; }; };
    // one Q scale on every row, so that the per-tensor kernel can take it for its Q descale; a K
    // descale of a power of 2, which both kernels fold into scale_s exactly
    const auto spike_diff = [](auto& c) {
        c.dynq.q_fill    = "spike";
        c.dynq.k_descale = 0.25f;
        c.dynq.diff_pt   = true;
    };
    return {
        // linear K/V: one split (still on the split-kv kernel), a partial last tile, an unpadded
        // seqlen_k (2048), 32 splits
        DynQ("lin_ctx1_ns1", 1, 1, {1}, 1, no_mask, false),
        DynQ("lin_ctx65_ns3_swa", 1, 1, {65}, 3, swa, false),
        DynQ("lin_ctx2048_ns8", 2, 1, {2048}, 8, no_mask, false),
        DynQ("lin_ctx2049_ns8_swa", 2, 1, {2049}, 8, swa, false),
        DynQ("lin_ctx8192_ns32", 1, 1, {8192}, 32, no_mask, false),
        DynQ("lin_hk2_ctx129_ns3", 1, 2, {129}, 3, no_mask, false),
        With(DynQ("lin_ctx1000_ns3_swa_nolse", 1, 1, {1000}, 3, swa, false),
             [](auto& c) { c.lse = false; }),
        // vectorized pages; ctx 0 among the batch
        DynQ("v5_ctx1_ns1", 1, 1, {1}, 1, no_mask, true),
        DynQ("v5_ctx65_ns3_swa", 1, 1, {65}, 3, swa, true),
        DynQ("v5_ctx2049_ns8_swa", 1, 1, {2049}, 8, swa, true),
        DynQ("v5_ctx8191_ns32", 1, 1, {8191}, 32, no_mask, true),
        // several clusters a tile combine in the split kernel
        With(DynQ("v5_ctx9000_ns32_causal", 1, 1, {9000}, 32, "b", true),
             [](auto& c) { c.cluster_splits = 16; }),
        DynQ("v5_hk2_ns3", 2, 2, {65, 129}, 3, no_mask, true),
        DynQ("v5_b8_mixed_ns8", 8, 1, {0, 1, 17, 33, 65, 129, 2049, 8192}, 8, swa, true),
        // the Q fills of dynq_fill_q_row
        With(DynQ("lin_range_ns3", 2, 1, {1000}, 3, no_mask, false), q_fill("range")),
        With(DynQ("v5_tiny_zero_heads_ns3", 1, 1, {65}, 3, no_mask, true),
             [](auto& c) {
                 c.dynq.q_fill     = "tiny";
                 c.dynq.zero_heads = {0, 5};
             }),
        With(DynQ("lin_round_ns3", 1, 1, {129}, 3, no_mask, false), q_fill("round")),
        With(DynQ("lin_overshoot_ns3", 1, 1, {129}, 3, no_mask, false), q_fill("overshoot")),
        With(DynQ("v5_ftz_ns3_swa", 1, 1, {129}, 3, swa, true), q_fill("ftz")),
        // bitwise equal to the per-tensor kernel on the host-quantized Q
        With(DynQ("lin_spike_diff_ns3_swa", 2, 1, {1000}, 3, swa, false), spike_diff),
        With(DynQ("v5_spike_diff_ns8_swa", 4, 1, {1, 65, 2048, 9000}, 8, swa, true), spike_diff),
        // num_splits 0: the runner's split heuristic, also with the dropout it ignores
        DynQ("lin_ctx1000_nsauto", 1, 1, {1000}, 0, no_mask, false),
        With(DynQ("lin_ctx1000_nsauto_dropout", 1, 1, {1000}, 0, no_mask, false),
             [](auto& c) { c.p_drop = 0.1f; }),
        DynQ("v5_ctx1000_nsauto", 1, 1, {1000}, 0, no_mask, true),
    };
}

class SplitKVDynQ : public TestWithParam<DynQCase>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVDynQ);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVDynQ,
                         ValuesIn(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>
                                      ? DynQCases()
                                      : std::vector<DynQCase>{}),
                         [](const auto& test_info) { return test_info.param.name; });

TEST_P(SplitKVDynQ, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "the dynamic Q split-kv instances exist only on gfx1250";
    const DynQCase& c = GetParam();
    fmha_fwd_kv_options kv;
    if(c.vectorized)
        kv = fmha_fwd_kv_options{"vectorized", "", kSglangBlockTableWidth};
    const ck_tile::index_t page_block_size = c.vectorized ? 64 : 0;

    // stream_config.log_level_ 1 has the api print the kernel names
    testing::internal::CaptureStdout();
    const auto result = fmha_fwd_run<DataTypeConfig>(
        mode_enum::batch,
        c.batch,
        16, // nhead
        c.nhead_k,
        {1},
        c.seqlen_k,
        128,
        128,
        0,     // seqlen_knew
        {-1},  // seqlen_qpads
        {-1},  // seqlen_kpads
        {},    // q_eff_lens_per_batch
        {},    // kv_eff_lens_per_batch
        0,     // rotary_dim
        true,  // i_perm
        true,  // o_perm
        0,     // scale_s
        0,     // logits_soft_cap
        true,  // is_v_rowmajor
        c.lse, // lse
        page_block_size,
        false,    // use_cache_batch_idx
        "n",      // bias_str
        c.p_drop, // p_drop
        0,        // drop_seed
        0,        // drop_offset
        false,    // drop_prefs
        c.mask,
        "dynq",
        true, // is_rotary_interleaved
        c.num_splits,
        "3",
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1, // do_validation
        0, // init_sink
        1, // pack_gqa
        stream_config,
        std::nullopt,
        nullptr,
        false, // store_max_logits
        kv,
        {},
        c.dynq);
    const std::string out = testing::internal::GetCapturedStdout();
    ASSERT_EQ(result, fwd_result::success) << out;
    // the dynamic Q instance ran, through the split-kv api even with one split
    EXPECT_NE(out.find(c.vectorized ? "_b16x64x128x128x64x128_" : "_b16x128x128x128x128x128_"),
              std::string::npos)
        << out;
    const std::string kernel_tail = c.vectorized ? "_nsink_dynq_vectorized, " : "_nsink_dynq, ";
    EXPECT_NE(out.find(kernel_tail), std::string::npos) << out;
    if(0 <= c.cluster_splits && HasFullCluster())
        EXPECT_EQ(PrintedClusterSplits(out), c.cluster_splits) << out;
    if(c.dynq.diff_pt)
    {
        EXPECT_NE(out.find("_nsink_pertensor"), std::string::npos) << out;
        EXPECT_NE(out.find("dynq_diff:same"), std::string::npos) << out;
    }
}

// MakeVectorizedKVApi's decode as dynamic Q: bf16 Q, the K and V descales only; on linear K/V the
// 64-key page is one sequence. DynQReject changes one field the api must refuse; DynQApiAccepts
// shows the refusals are not an api that refuses everything.
static VectorizedKVApi MakeDynQApi(bool vectorized)
{
    auto api = MakeVectorizedKVApi();
    const std::size_t q_bytes =
        static_cast<std::size_t>(api.args.nhead_q) * api.args.hdim_q * sizeof(ck_tile::bf16_t);
    api.buffers.push_back(std::make_unique<ck_tile::DeviceMem>(q_bytes));
    api.buffers.back()->SetZero();
    api.args.q_ptr         = api.buffers.back()->GetDeviceBuffer();
    api.args.q_descale_ptr = nullptr;
    api.traits.qscale_type = quant_scale_enum::dynamic_q;
    if(!vectorized)
    {
        api.traits.kv_memory_layout = ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
        api.args.block_table_ptr    = nullptr;
        api.args.batch_stride_block_table = 0;
        api.args.page_block_size          = 0;
    }
    return api;
}

TEST(TestCkTileFmhaFwd, DynQApiAccepts)
{
    if(!std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16> || !ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "the dynamic Q split-kv instances exist only for fp8bf16 on gfx1250";
    for(const bool vectorized : {false, true})
    {
        auto api = MakeDynQApi(vectorized);
        testing::internal::CaptureStdout();
        const float rc =
            fmha_fwd_splitkv(api.traits, api.args, ck_tile::stream_config{nullptr, false, 1});
        const std::string out = testing::internal::GetCapturedStdout();
        HIP_CHECK_ERROR(hipDeviceSynchronize());
        ASSERT_GE(rc, 0) << out;
        const std::string kernel_tail = vectorized ? "_nsink_dynq_vectorized, " : "_nsink_dynq, ";
        EXPECT_NE(out.find(kernel_tail), std::string::npos) << out;
    }
}

struct DynQRejectCase
{
    const char* name;
    void (*edit)(fmha_fwd_splitkv_traits&, fmha_fwd_splitkv_args&);
};

static std::vector<DynQRejectCase> DynQRejectCases()
{
    return {
        {"sink", [](auto& traits, auto&) { traits.has_sink = true; }},
        {"q_descale", [](auto&, auto& args) { args.q_descale_ptr = args.k_descale_ptr; }},
        {"no_k_descale", [](auto&, auto& args) { args.k_descale_ptr = nullptr; }},
        {"no_v_descale", [](auto&, auto& args) { args.v_descale_ptr = nullptr; }},
        {"fp16", [](auto& traits, auto&) { traits.data_type = "fp16"; }},
    };
}

class DynQReject : public TestWithParam<std::tuple<DynQRejectCase, bool>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(DynQReject);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         DynQReject,
                         Combine(ValuesIn(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>
                                              ? DynQRejectCases()
                                              : std::vector<DynQRejectCase>{}),
                                 Bool()), // vectorized
                         [](const auto& test_info) {
                             const std::string layout =
                                 std::get<1>(test_info.param) ? "_vectorized" : "_linear";
                             return std::get<0>(test_info.param).name + layout;
                         });

TEST_P(DynQReject, DataTypeConfig)
{
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "the dynamic Q split-kv instances exist only on gfx1250";
    const auto& [reject, vectorized] = GetParam();
    auto api                         = MakeDynQApi(vectorized);
    reject.edit(api.traits, api.args);
    testing::internal::CaptureStdout();
    const float rc =
        fmha_fwd_splitkv(api.traits, api.args, ck_tile::stream_config{nullptr, false, 1});
    const std::string out = testing::internal::GetCapturedStdout();
    HIP_CHECK_ERROR(hipDeviceSynchronize());
    EXPECT_LT(rc, 0) << out;
}

// fmha_fwd_splitkv() on an fp8 decode given on the host: Q (16 heads x 128), K and V (one head,
// seqlen_k x 128) and the per-tensor descales {q, k, v}. O (16 x 128) and the LSE (16) come back
// as float, the kernel names in out.
struct Fp8SplitResult
{
    float api_rc;
    std::string out;
    std::vector<float> o;
    std::vector<float> lse;
};

static Fp8SplitResult RunFp8Split(const std::vector<ck_tile::fp8_t>& q,
                                  const std::vector<ck_tile::fp8_t>& k,
                                  const std::vector<ck_tile::fp8_t>& v,
                                  const std::array<float, 3>& descale,
                                  int num_splits,
                                  const std::string& mask_str)
{
    using TypeConfig                  = FmhaFwdTypeConfig<FmhaFwdFp8Bf16>;
    using ODataType                   = TypeConfig::ODataType;
    using LSEDataType                 = TypeConfig::LSEDataType;
    constexpr ck_tile::index_t kNhead = 16;
    constexpr ck_tile::index_t kHdim  = 128;
    const auto seqlen_k               = static_cast<ck_tile::index_t>(k.size() / kHdim);
    const mask_info mask              = mask_info::decode(mask_str, 1, seqlen_k);

    std::vector<std::unique_ptr<ck_tile::DeviceMem>> buffers;
    // a device copy of host, or zeros
    const auto device_buffer = [&](std::size_t bytes, const void* host = nullptr) {
        buffers.push_back(std::make_unique<ck_tile::DeviceMem>(bytes));
        buffers.back()->SetZero();
        if(host != nullptr)
            buffers.back()->ToDevice(host);
        return buffers.back()->GetDeviceBuffer();
    };
    // NaN until the kernel writes them
    ck_tile::DeviceMem o_buf(kNhead * kHdim * sizeof(ODataType));
    ck_tile::DeviceMem lse_buf(kNhead * sizeof(LSEDataType));
    o_buf.SetBytePattern(0xff);
    lse_buf.SetBytePattern(0xff);

    fmha_fwd_splitkv_traits t{};
    t.hdim_q              = kHdim;
    t.hdim_v              = kHdim;
    t.data_type           = "fp8bf16";
    t.is_group_mode       = false;
    t.is_v_rowmajor       = true;
    t.has_logits_soft_cap = false;
    t.mask_type           = mask.type;
    t.bias_type           = bias_enum::no_bias;
    t.has_lse             = true;
    t.qscale_type         = quant_scale_enum::pertensor;

    // Q [head][d], K and V [key][d], the split workspace [head][split][d]
    fmha_fwd_splitkv_args a{};
    a.q_ptr       = device_buffer(q.size() * sizeof(ck_tile::fp8_t), q.data());
    a.k_ptr       = device_buffer(k.size() * sizeof(ck_tile::fp8_t), k.data());
    a.v_ptr       = device_buffer(v.size() * sizeof(ck_tile::fp8_t), v.data());
    a.lse_acc_ptr = device_buffer(kNhead * num_splits * sizeof(TypeConfig::LSEDataType));
    a.o_acc_ptr   = device_buffer(kNhead * num_splits * kHdim * sizeof(TypeConfig::OaccDataType));
    a.lse_ptr     = lse_buf.GetDeviceBuffer();
    a.o_ptr       = o_buf.GetDeviceBuffer();
    const auto* descale_dev =
        static_cast<const float*>(device_buffer(sizeof(descale), descale.data()));
    a.q_descale_ptr = descale_dev;
    a.k_descale_ptr = descale_dev + 1;
    a.v_descale_ptr = descale_dev + 2;

    a.batch        = 1;
    a.seqlen_q     = 1;
    a.max_seqlen_q = 1;
    a.seqlen_k     = seqlen_k;
    a.hdim_q       = kHdim;
    a.hdim_v       = kHdim;
    a.nhead_q      = kNhead;
    a.nhead_k      = 1;
    a.num_splits   = num_splits;
    a.scale_s      = 1.f / std::sqrt(static_cast<float>(kHdim));
    a.scale_p      = 1.f;
    a.scale_o      = 1.f;

    a.stride_q             = kHdim;
    a.stride_k             = kHdim;
    a.stride_v             = kHdim;
    a.stride_o_acc         = kHdim;
    a.stride_o             = kHdim;
    a.nhead_stride_q       = kHdim;
    a.nhead_stride_k       = seqlen_k * kHdim;
    a.nhead_stride_v       = seqlen_k * kHdim;
    a.nhead_stride_lse     = 1;
    a.nhead_stride_lse_acc = num_splits;
    a.nhead_stride_o_acc   = num_splits * kHdim;
    a.nhead_stride_o       = kHdim;
    a.batch_stride_q       = kNhead * kHdim;
    a.batch_stride_k       = seqlen_k * kHdim;
    a.batch_stride_v       = seqlen_k * kHdim;
    a.batch_stride_lse     = kNhead;
    a.batch_stride_lse_acc = kNhead * num_splits;
    a.batch_stride_o_acc   = kNhead * num_splits * kHdim;
    a.batch_stride_o       = kNhead * kHdim;
    a.split_stride_lse_acc = 1;
    a.split_stride_o_acc   = kHdim;

    a.window_size_left  = mask.left;
    a.window_size_right = mask.right;
    a.sink_size         = mask.sink;
    a.mask_type         = static_cast<ck_tile::index_t>(mask.type);

    Fp8SplitResult r;
    testing::internal::CaptureStdout();
    r.api_rc = fmha_fwd_splitkv(t, a, ck_tile::stream_config{nullptr, false, 1});
    r.out    = testing::internal::GetCapturedStdout();
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    std::vector<ODataType> o(kNhead * kHdim);
    std::vector<LSEDataType> lse(kNhead);
    o_buf.FromDevice(o.data());
    lse_buf.FromDevice(lse.data());
    for(const ODataType x : o)
        r.o.push_back(ck_tile::type_convert<float>(x));
    r.lse.assign(lse.begin(), lse.end());
    return r;
}

// fp8 P is 448 p, the e4m3 maximum at p = 1, so p of a row's largest score must be exactly 1
// however large the scores: here all of them 448 x 448 x 128 x 2 x 2 / sqrt(128), so O is V.
class SplitKVFp8LargeScores : public TestWithParam<std::tuple<bool, std::string>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVFp8LargeScores);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVFp8LargeScores,
                         Combine(EnableTestIf(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>),
                                 Values("0", "b")));

TEST_P(SplitKVFp8LargeScores, DataTypeConfig)
{
    auto [_, mask_str] = GetParam();
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "fp8 split-kv instances exist only on gfx1250";
    constexpr int kNhead     = 16;
    constexpr int kHdim      = 128;
    constexpr float kDescale = 2.f;
    // The combine kernel weighs a split by exp(its LSE - the final LSE), which at these scores is
    // rounded 1 up: two splits would weigh 2 / e in all, so seqlen_k 64 keeps one split.
    constexpr int kSeqlenK = 64;

    const auto fp8_max = ck_tile::numeric<ck_tile::fp8_t>::max();
    const auto fp8_one = ck_tile::type_convert<ck_tile::fp8_t>(1.f);
    const auto r       = RunFp8Split(std::vector<ck_tile::fp8_t>(kNhead * kHdim, fp8_max),
                               std::vector<ck_tile::fp8_t>(kSeqlenK * kHdim, fp8_max),
                               std::vector<ck_tile::fp8_t>(kSeqlenK * kHdim, fp8_one),
                                     {kDescale, kDescale, 1.f},
                               2, // num_splits
                               mask_str);
    ASSERT_GE(r.api_rc, 0) << r.out;

    const double max_value = ck_tile::type_convert<float>(fp8_max);
    const double score =
        kDescale * kDescale / std::sqrt(static_cast<double>(kHdim)) * max_value * max_value * kHdim;
    const double lse = score + std::log(static_cast<double>(kSeqlenK));
    const auto bad_o =
        std::count_if(r.o.begin(), r.o.end(), [](float x) { return !(std::abs(x - 1.f) < 1e-2f); });
    EXPECT_EQ(bad_o, 0) << "O[0] = " << r.o[0] << r.out;
    for(const float row_lse : r.lse)
        EXPECT_NEAR(row_lse, lse, 1e-5 * lse) << r.out;
}

// A zero q * k descale, or one that underflows to 0, makes every score 0: attention is uniform,
// so O is the mean of V and the LSE log(seqlen_k), with masked scores and the -inf initial row
// max in the softmax.
class SplitKVFp8ZeroScale
    : public TestWithParam<std::tuple<bool, std::string, std::tuple<float, float>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVFp8ZeroScale);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVFp8ZeroScale,
                         Combine(EnableTestIf(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>),
                                 Values("0", "b"),
                                 Values(std::tuple{0.f, 1.f},
                                        std::tuple{0x1p-80f, 0x1p-80f}))); // q, k descale

TEST_P(SplitKVFp8ZeroScale, DataTypeConfig)
{
    auto [_, mask_str, qk_descale] = GetParam();
    auto [q_descale, k_descale]    = qk_descale;
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "fp8 split-kv instances exist only on gfx1250";
    constexpr int kNhead   = 16;
    constexpr int kHdim    = 128;
    constexpr int kSeqlenK = 1000;

    // finite Q and K, and V of exact fp8 values that vary along the keys and d
    std::vector<ck_tile::fp8_t> q(kNhead * kHdim);
    std::vector<ck_tile::fp8_t> k(kSeqlenK * kHdim);
    std::vector<ck_tile::fp8_t> v(kSeqlenK * kHdim);
    for(std::size_t i = 0; i < q.size(); ++i)
        q[i] = ck_tile::type_convert<ck_tile::fp8_t>(static_cast<float>(i % 7) - 3.f);
    for(std::size_t i = 0; i < k.size(); ++i)
    {
        k[i] = ck_tile::type_convert<ck_tile::fp8_t>(static_cast<float>(i % 5) - 2.f);
        v[i] = ck_tile::type_convert<ck_tile::fp8_t>(0.25f * static_cast<float>(i % 9));
    }
    const auto r = RunFp8Split(q, k, v, {q_descale, k_descale, 1.f}, 3, mask_str);
    ASSERT_GE(r.api_rc, 0) << r.out;

    std::vector<double> mean_v(kHdim, 0.);
    for(int i_k = 0; i_k < kSeqlenK; ++i_k)
        for(int d = 0; d < kHdim; ++d)
            mean_v[d] += ck_tile::type_convert<float>(v[i_k * kHdim + d]) / kSeqlenK;
    int bad_o = 0;
    for(int h = 0; h < kNhead; ++h)
        for(int d = 0; d < kHdim; ++d)
            bad_o += !(std::abs(r.o[h * kHdim + d] - mean_v[d]) < 1e-2);
    EXPECT_EQ(bad_o, 0) << "O[0] = " << r.o[0] << ", mean V[0] = " << mean_v[0] << r.out;
    for(const float row_lse : r.lse)
        EXPECT_NEAR(row_lse, std::log(static_cast<double>(kSeqlenK)), 1e-3) << r.out;
}

// RunFp8Split on vectorized pages, one split: every element of Q, of K and of V holds one value, so
// the result does not depend on the layout inside a page. The last page holds keys past seqlen_k
// unless seqlen_k is a multiple of the page.
static Fp8SplitResult RunFp8SplitVectorized(
    float q_value, float k_value, float v_value, const std::array<float, 3>& descale, int seqlen_k)
{
    using TypeConfig  = FmhaFwdTypeConfig<FmhaFwdFp8Bf16>;
    using ODataType   = TypeConfig::ODataType;
    using LSEDataType = TypeConfig::LSEDataType;

    auto api                 = MakeVectorizedKVApi();
    auto& a                  = api.args;
    const auto nhead         = static_cast<std::size_t>(a.nhead_q);
    const auto hdim          = static_cast<std::size_t>(a.hdim_q);
    const int num_pages      = (seqlen_k + a.page_block_size - 1) / a.page_block_size;
    const auto device_buffer = [&](std::size_t bytes, const void* host) {
        api.buffers.push_back(std::make_unique<ck_tile::DeviceMem>(bytes));
        api.buffers.back()->ToDevice(host);
        return api.buffers.back()->GetDeviceBuffer();
    };
    const auto fp8_buffer = [&](std::size_t size, float value) {
        const std::vector<ck_tile::fp8_t> host(size, ck_tile::type_convert<ck_tile::fp8_t>(value));
        return device_buffer(size * sizeof(ck_tile::fp8_t), host.data());
    };

    std::vector<int32_t> block_table(num_pages);
    for(int i = 0; i < num_pages; ++i)
        block_table[i] = i;
    const int32_t seqlen_k_host[1] = {seqlen_k};

    a.q_ptr                    = fp8_buffer(nhead * hdim, q_value);
    a.k_ptr                    = fp8_buffer(num_pages * a.page_block_size * hdim, k_value);
    a.v_ptr                    = fp8_buffer(num_pages * a.page_block_size * hdim, v_value);
    a.block_table_ptr          = device_buffer(num_pages * sizeof(int32_t), block_table.data());
    a.batch_stride_block_table = num_pages;
    a.seqlen_k_ptr             = device_buffer(sizeof(seqlen_k_host), seqlen_k_host);
    a.seqlen_k                 = seqlen_k;
    const auto* descale_dev =
        static_cast<const float*>(device_buffer(sizeof(descale), descale.data()));
    a.q_descale_ptr = descale_dev;
    a.k_descale_ptr = descale_dev + 1;
    a.v_descale_ptr = descale_dev + 2;
    // NaN until the kernel writes them
    ck_tile::DeviceMem o_buf(nhead * hdim * sizeof(ODataType));
    ck_tile::DeviceMem lse_buf(nhead * sizeof(LSEDataType));
    o_buf.SetBytePattern(0xff);
    lse_buf.SetBytePattern(0xff);
    a.o_ptr   = o_buf.GetDeviceBuffer();
    a.lse_ptr = lse_buf.GetDeviceBuffer();

    Fp8SplitResult r;
    testing::internal::CaptureStdout();
    r.api_rc = fmha_fwd_splitkv(api.traits, a, ck_tile::stream_config{nullptr, false, 1});
    r.out    = testing::internal::GetCapturedStdout();
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    std::vector<ODataType> o(nhead * hdim);
    std::vector<LSEDataType> lse(nhead);
    o_buf.FromDevice(o.data());
    lse_buf.FromDevice(lse.data());
    for(const ODataType x : o)
        r.o.push_back(ck_tile::type_convert<float>(x));
    r.lse.assign(lse.begin(), lse.end());
    return r;
}

// SplitKVFp8ZeroScale and SplitKVFp8LargeScores on the vectorized decode pipeline: 65 keys take
// its cooperative loop and 257 its wave-split loop, both with masked keys in the last page.
class SplitKVFp8Vectorized : public TestWithParam<std::tuple<bool, int>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SplitKVFp8Vectorized);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SplitKVFp8Vectorized,
                         Combine(EnableTestIf(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>),
                                 Values(65, 257))); // seqlen_k

TEST_P(SplitKVFp8Vectorized, ZeroScale)
{
    auto [_, seqlen_k] = GetParam();
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "fp8 split-kv instances exist only on gfx1250";
    constexpr float kValue = 0.5f;
    const auto r           = RunFp8SplitVectorized(1.f, kValue, kValue, {0.f, 1.f, 1.f}, seqlen_k);
    ASSERT_GE(r.api_rc, 0) << r.out;
    EXPECT_NE(r.out.find("_pertensor_vectorized"), std::string::npos) << r.out;

    const auto bad_o = std::count_if(
        r.o.begin(), r.o.end(), [](float x) { return !(std::abs(x - kValue) < 1e-2f); });
    EXPECT_EQ(bad_o, 0) << "O[0] = " << r.o[0] << r.out;
    for(const float row_lse : r.lse)
        EXPECT_NEAR(row_lse, std::log(static_cast<double>(seqlen_k)), 1e-3) << r.out;
}

TEST_P(SplitKVFp8Vectorized, LargeScores)
{
    auto [_, seqlen_k] = GetParam();
    if(!ck_tile::is_gfx125_supported())
        GTEST_SKIP() << "fp8 split-kv instances exist only on gfx1250";
    constexpr int kHdim      = 128;
    constexpr float kDescale = 2.f;
    const float max_value = ck_tile::type_convert<float>(ck_tile::numeric<ck_tile::fp8_t>::max());
    const auto r =
        RunFp8SplitVectorized(max_value, max_value, 1.f, {kDescale, kDescale, 1.f}, seqlen_k);
    ASSERT_GE(r.api_rc, 0) << r.out;

    const double score = static_cast<double>(kDescale) * kDescale /
                         std::sqrt(static_cast<double>(kHdim)) * max_value * max_value * kHdim;
    const double lse = score + std::log(static_cast<double>(seqlen_k));
    const auto bad_o =
        std::count_if(r.o.begin(), r.o.end(), [](float x) { return !(std::abs(x - 1.f) < 1e-2f); });
    EXPECT_EQ(bad_o, 0) << "O[0] = " << r.o[0] << r.out;
    for(const float row_lse : r.lse)
        EXPECT_NEAR(row_lse, lse, 1e-5 * lse) << r.out;
}

#endif // CK_TILE_FMHA_FWD_SPLITKV_API

#if CK_TILE_FMHA_FWD_APPENDKV_API

class AppendKV : public TestWithParam<std::tuple<std::tuple<int, int>,
                                                 bool,
                                                 bool,
                                                 std::tuple<int, bool>,
                                                 int,
                                                 std::tuple<int, int, int, int, int, std::string>>>
{
};

INSTANTIATE_TEST_SUITE_P(
    TestCkTileFmhaFwd,
    AppendKV,
    Combine(AppendKVHDimValues,
            Bool(),            // layouts of k and v are controlled by i_perm
            IsVRowmajorValues, // layout of v is controlled by is_v_rowmajor
            ValuesIn({std::tuple{0, true}, std::tuple{0, false}, std::tuple{128, false}}),
            Values(1, 64, -1),
            Values(std::tuple{3, 3, -1, 60, 129, "t:32,32"},
                   std::tuple{3, 2, 2, 256, 256, "0"},
                   std::tuple{2, 3, 1, 264, 265, "1"},
                   std::tuple{4, 4, 2, 71, 64, "1"})));

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AppendKV);

TEST_P(AppendKV, DataTypeConfig)
{
    auto [hdims,
          i_perm,
          is_v_rowmajor,
          page_block_size_use_cache_batch_idx,
          seqlen_knew,
          dims_mask]                            = GetParam();
    auto [hdim_q, hdim_v]                       = hdims;
    auto [page_block_size, use_cache_batch_idx] = page_block_size_use_cache_batch_idx;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str] = dims_mask;

    seqlen_knew = seqlen_knew == -1 ? seqlen_k : seqlen_knew;

    auto result = fmha_fwd_run<DataTypeConfig>(mode_enum::batch,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               seqlen_knew,         // seqlen_knew
                                               {-1},                // seqlen_qpads
                                               {-1},                // seqlen_kpads
                                               {},                  // q_eff_lens_per_batch
                                               {},                  // kv_eff_lens_per_batch
                                               0,                   // rotary_dim
                                               i_perm,              // i_perm
                                               true,                // o_perm
                                               0,                   // scale_s
                                               0,                   // logits_soft_cap
                                               is_v_rowmajor,       // is_v_rowmajor
                                               def_lse,             // lse
                                               page_block_size,     // page_block_size
                                               use_cache_batch_idx, // use_cache_batch_idx
                                               "n",                 // bias_str
                                               0.0f,                // p_drop
                                               0,                   // drop_seed
                                               0,                   // drop_offset
                                               false,               // drop_prefs
                                               mask_str,            // mask_str
                                               qscale_str,
                                               false, // is_rotary_interleaved
                                               1,     // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

class AppendKVRoPE
    : public TestWithParam<std::tuple<bool,
                                      std::tuple<int, int>,
                                      bool,
                                      bool,
                                      std::tuple<int, bool>,
                                      int,
                                      std::tuple<int, int, int, int, int, std::string>>>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AppendKVRoPE);

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         AppendKVRoPE,
                         Combine(EnableTestIf(!std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>),
                                 AppendKVHDimValues,
                                 Bool(),            // layouts of k and v are controlled by i_perm
                                 IsVRowmajorValues, // layout of v is controlled by is_v_rowmajor
                                 Values(std::tuple{0, false},
                                        std::tuple{16, true},
                                        std::tuple{32, false},
                                        std::tuple{-1, true}),
                                 Values(16, 50, -1),
                                 Values(std::tuple{2, 3, -1, 60, 129, "t:32,32"},
                                        std::tuple{1, 2, 1, 128, 55, "0"},
                                        std::tuple{3, 4, 2, 72, 128, "1"})));

TEST_P(AppendKVRoPE, DataTypeConfig)
{
    auto [_, hdims, i_perm, is_v_rowmajor, rotary, seqlen_knew, dims_mask] = GetParam();
    auto [hdim_q, hdim_v]                                                  = hdims;
    auto [rotary_dim, is_rotary_interleaved]                               = rotary;
    auto [batch, nhead, nhead_k, seqlen_q, seqlen_k, mask_str]             = dims_mask;

    rotary_dim  = rotary_dim == -1 ? hdim_q : rotary_dim;
    seqlen_knew = seqlen_knew == -1 ? seqlen_k : seqlen_knew;

    auto result = fmha_fwd_run<DataTypeConfig>(mode_enum::batch,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               {adjust_seqlen(seqlen_q)},
                                               {adjust_seqlen(seqlen_k)},
                                               hdim_q,
                                               hdim_v,
                                               seqlen_knew,   // seqlen_knew
                                               {-1},          // seqlen_qpads
                                               {-1},          // seqlen_kpads
                                               {},            // q_eff_lens_per_batch
                                               {},            // kv_eff_lens_per_batch
                                               rotary_dim,    // rotary_dim
                                               i_perm,        // i_perm
                                               true,          // o_perm
                                               0,             // scale_s
                                               0,             // logits_soft_cap
                                               is_v_rowmajor, // is_v_rowmajor
                                               true,          // lse
                                               0,             // page_block_size
                                               false,         // use_cache_batch_idx
                                               "n",           // bias_str
                                               0.0f,          // p_drop
                                               0,             // drop_seed
                                               0,             // drop_offset
                                               false,         // drop_prefs
                                               mask_str,      // mask_str
                                               qscale_str,
                                               is_rotary_interleaved, // is_rotary_interleaved
                                               1,                     // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

#endif // CK_TILE_FMHA_FWD_APPENDKV_API

// ---------------------------------------------------------------
// Parameterized padding tests (batch & group) using Combine+Values
// ---------------------------------------------------------------

using PaddingParam = std::tuple<mode_enum,        // mode
                                int,              // batch
                                int,              // nhead
                                int,              // nhead_k
                                std::vector<int>, // seqlen_qs (logical)
                                std::vector<int>, // seqlen_ks (logical)
                                std::vector<int>, // seqlen_qpads (physical padded lengths)
                                std::vector<int>, // seqlen_kpads (physical padded lengths)
                                std::vector<int>, // q_eff_lens
                                std::vector<int>, // kv_eff_lens
                                bool,             // i_perm
                                bool,             // o_perm
                                std::string>;     // mask_str

class PaddingCases : public TestWithParam<PaddingParam>
{
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(PaddingCases);

// Build padding test params programmatically to enforce constraints
static std::vector<PaddingParam> BuildPaddingParams()
{
    std::vector<PaddingParam> params;

    if constexpr(ck_tile::is_any_of<DataTypeConfig,
                                    FmhaFwdFp8Bf16,
                                    FmhaFwdMxFp8,
                                    FmhaFwdMxFp8Bf16,
                                    FmhaFwdMxFp4>::value)
    {
        return params;
    }

    // mask variants to cover
    const std::vector<std::string> mask_variants{"0", "t:50,64", "b:32,40"};
    const std::vector<std::string> mask_variants_reduced{"0", "t:50,64"}; // used for trimmed sets

    // Representative ratio pairs (q_ratio, k_ratio) to avoid explosion
    const std::vector<std::pair<double, double>> ratio_pairs_full{
        {1.0, 1.0}, // both full
        {1.0, 0.5}, // q full, k half
        {0.5, 1.0}, // q half, k full
    };
    const std::vector<std::pair<double, double>> ratio_pairs_reduced{{1.0, 1.0}, {0.5, 1.0}};

    // candidate physical seqlens for batch mode (single value) & for group mode (per batch)
    const std::vector<int> physical_lengths_full{64, 128, 256};
    const std::vector<int> physical_lengths_reduced{64};

    // batch sizes to sample
    const std::vector<int> batch_sizes{1, 4};
    // --------------------------------------------------------------------
    // Head configuration space (cover MHA, GQA, MQA)
    //  - Standard MHA: nhead_k == -1 (treated internally as nhead)
    //  - GQA: nhead_k > 0 and nhead % nhead_k == 0, nhead_k < nhead
    //  - MQA: nhead_k == 1
    // We choose (9, -1), (9, 3), (9, 1) so that divisibility holds. Full
    // combinatorics only applied to the first (standard) configuration to
    // avoid test explosion.
    // --------------------------------------------------------------------
    struct HeadCfg
    {
        int nhead;
        int nhead_k; // -1 for standard; else must divide nhead
        bool full;   // whether to use full coverage sets
    };
    const std::vector<HeadCfg> head_cfgs = {
        {9, -1, true}, // MHA full
        {9, 3, false}, // GQA reduced (nhead/nhead_k=3)
        {9, 1, false}  // MQA reduced
    };

    // Helper to clamp and ensure >=1
    auto logical_len = [](int physical, double ratio) {
        int v = static_cast<int>(std::round(physical * ratio));
        v     = std::max(1, std::min(v, physical));
        return v;
    };
    // Iterate over head configurations
    for(const auto& hc : head_cfgs)
    {
        const auto& ratio_pairs        = hc.full ? ratio_pairs_full : ratio_pairs_reduced;
        const auto& phys_lengths_batch = hc.full ? physical_lengths_full : physical_lengths_reduced;
        const auto& phys_lengths_group_q = phys_lengths_batch; // reuse
        const auto& phys_lengths_group_k = phys_lengths_batch; // reuse
        const auto& masks                = hc.full ? mask_variants : mask_variants_reduced;

        // -----------------
        // Batch mode params (effective lengths only)
        // -----------------
        for(int b : batch_sizes)
        {
            for(int phys_qkv : phys_lengths_batch)
            {
                for(const auto& rkpair : ratio_pairs)
                {
                    double rq = rkpair.first;
                    double rk = rkpair.second;
                    std::vector<int> q_eff(b), kv_eff(b);
                    int log_q = logical_len(phys_qkv, rq);
                    int log_k = logical_len(phys_qkv, rk);
                    for(int i = 0; i < b; ++i)
                    {
                        q_eff[i]  = log_q;
                        kv_eff[i] = log_k;
                    }
                    for(const auto& mask : masks)
                    {
                        params.emplace_back(PaddingParam{mode_enum::batch,
                                                         b,
                                                         hc.nhead,
                                                         hc.nhead_k,
                                                         {phys_qkv}, // seqlen_qs
                                                         {phys_qkv}, // seqlen_ks
                                                         {},         // seqlen_qpads
                                                         {},         // seqlen_kpads
                                                         q_eff,
                                                         kv_eff,
                                                         true,
                                                         true,
                                                         mask});
                    }
                }
                // Single-token logical length case (both q & k = 1)
                for(const auto& mask : masks)
                {
                    std::vector<int> q_eff(b, 1), kv_eff(b, 1);
                    params.emplace_back(PaddingParam{mode_enum::batch,
                                                     b,
                                                     hc.nhead,
                                                     hc.nhead_k,
                                                     {phys_qkv},
                                                     {phys_qkv},
                                                     {},
                                                     {},
                                                     q_eff,
                                                     kv_eff,
                                                     true,
                                                     true,
                                                     mask});
                }
            }
        }

        // -----------------
        // Group mode params (physical padding + logical variants)
        // -----------------
        for(int b : batch_sizes)
        {
            for(int phys_q : phys_lengths_group_q)
            {
                for(int phys_k : phys_lengths_group_k)
                {
                    for(const auto& rkpair : ratio_pairs)
                    {
                        double rq = rkpair.first;
                        double rk = rkpair.second;
                        std::vector<int> seqlen_qs(b), seqlen_ks(b), seqlen_qpads(b),
                            seqlen_kpads(b);
                        for(int i = 0; i < b; ++i)
                        {
                            seqlen_qpads[i] = phys_q;
                            seqlen_kpads[i] = phys_k;
                            seqlen_qs[i]    = logical_len(phys_q, rq);
                            seqlen_ks[i]    = logical_len(phys_k, rk);
                        }
                        std::array<std::pair<std::vector<int>, std::vector<int>>, 3> pad_variants{
                            std::pair{seqlen_qpads, seqlen_kpads}, // both
                            std::pair{seqlen_qpads, seqlen_ks},    // only q padding
                            std::pair{seqlen_qs, seqlen_kpads}     // only kv padding
                        };
                        for(const auto& mask : masks)
                        {
                            for(const auto& pv : pad_variants)
                            {
                                params.emplace_back(PaddingParam{mode_enum::group,
                                                                 b,
                                                                 hc.nhead,
                                                                 hc.nhead_k,
                                                                 seqlen_qs,
                                                                 seqlen_ks,
                                                                 pv.first,
                                                                 pv.second,
                                                                 {},
                                                                 {},
                                                                 true,
                                                                 true,
                                                                 mask});
                            }
                        }
                    }
                    // Single-token logical length case
                    for(const auto& mask : masks)
                    {
                        std::vector<int> seqlen_qs(b, 1), seqlen_ks(b, 1);
                        std::vector<int> seqlen_qpads(b, phys_q), seqlen_kpads(b, phys_k);
                        // both padding variant only (others degenerate)
                        params.emplace_back(PaddingParam{mode_enum::group,
                                                         b,
                                                         hc.nhead,
                                                         hc.nhead_k,
                                                         seqlen_qs,
                                                         seqlen_ks,
                                                         seqlen_qpads,
                                                         seqlen_kpads,
                                                         {},
                                                         {},
                                                         true,
                                                         true,
                                                         mask});
                    }
                }
            }
        }
    }

    return params;
}

static const std::vector<PaddingParam> kPaddingParams = BuildPaddingParams();

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd, PaddingCases, ValuesIn(kPaddingParams));

TEST_P(PaddingCases, DataTypeConfig)
{
    auto [mode,
          batch,
          nhead,
          nhead_k,
          seqlen_qs,
          seqlen_ks,
          seqlen_qpads,
          seqlen_kpads,
          q_eff_lens,
          kv_eff_lens,
          i_perm,
          o_perm,
          mask_str] = GetParam();

    // For batch mode we wrap single logical lengths with adjust_seqlen.
    std::vector<int> adj_qs =
        (mode == mode_enum::batch) ? std::vector<int>{adjust_seqlen(seqlen_qs.at(0))} : seqlen_qs;
    std::vector<int> adj_ks =
        (mode == mode_enum::batch) ? std::vector<int>{adjust_seqlen(seqlen_ks.at(0))} : seqlen_ks;

    const int hdim_q      = 64;
    const int hdim_v      = 64;
    const int seqlen_knew = 0;

    auto result = fmha_fwd_run<DataTypeConfig>(mode,
                                               batch,
                                               nhead,
                                               nhead_k,
                                               adj_qs,
                                               adj_ks,
                                               hdim_q,
                                               hdim_v,
                                               seqlen_knew,  // seqlen_knew
                                               seqlen_qpads, // seqlen_qpads
                                               seqlen_kpads, // seqlen_kpads
                                               q_eff_lens,   // q_eff_lens_per_batch
                                               kv_eff_lens,  // kv_eff_lens_per_batch
                                               0,            // rotary_dim
                                               i_perm,       // i_perm
                                               o_perm,       // o_perm
                                               0,            // scale_s
                                               0,            // logits_soft_cap
                                               def_is_v_rowmajor,
                                               def_lse,  // lse
                                               0,        // page_block_size
                                               false,    // use_cache_batch_idx
                                               "n",      // bias_str
                                               0.0f,     // p_drop
                                               0,        // drop_seed
                                               0,        // drop_offset
                                               false,    // drop_prefs
                                               mask_str, // mask_str
                                               qscale_str,
                                               true, // is_rotary_interleaved
                                               1,    // num_splits
                                               COMMON_ARGS);
    CHECK_RESULT(result);
}

// ============================================================================
// Sink combined with a sliding-window mask: tile-window offsets
// ----------------------------------------------------------------------------
// With a sink enabled, the qr_ks_vs pipelines first loop over a prefix of
// always-attended KV columns and then jump the K/V, bias and randval tile
// windows forward to seqlen_k_start. That jump must happen only when a sink
// phase actually ran, and only on its last iteration: the windows already start
// at kv_load_start, which equals seqlen_k_start when there is no sink prefix,
// so jumping unconditionally offsets them a second time.
//
// Reaching the case where the guard matters needs a window mask, so that
// seqlen_k_start > 0 for later query blocks, plus one of:
//   - sink_size == 0 while a sink pointer is set (init_sink != 0), giving
//     num_sink_loop == 0 with the windows already at seqlen_k_start;
//   - sink_size spanning more than one KV tile, giving num_sink_loop >= 2 so
//     that the first sink iteration is not the last one.
//
// Neither shape was covered before: a causal mask keeps seqlen_k_start == 0, so
// the extra offset is 0, and sink_size <= kN0 makes num_sink_loop == 1, where a
// guard on the first iteration coincides with a guard on the last.
//
// bias and hdim select the pipeline: elementwise bias or hdim 256 pick the
// non-async qr_ks_vs, where the K/V windows are affected too, while hdim 128
// with plain bias picks the async one; dropout exercises the randval window.
// ============================================================================

// hdim, bias_str, p_drop, seqlen_q/k, mask_str, init_sink
using SinkWindowParam = std::tuple<int, std::string, float, int, std::string, int>;

static const std::vector<SinkWindowParam> kSinkWindowParams = {
    // num_sink_loop == 0: sink pointer set, no sink columns, window mask
    {256, "n", 0.0f, 1024, "t:128,30", 1},
    {128, "e", 0.0f, 1024, "t:128,30", 1},
    // On gfx1250 both bias rows reach qr_tdm, where m is already log2-domain and the sink
    // pre-seed must carry scale_s. alibi has no fp8 instance, so only fp16/bf16 run it.
    {128, "a", 0.0f, 1024, "t:128,30", 1},
    // dropout exercises the randval window, which each pipeline guards separately. hdim 128
    // with plain bias routes to async, hdim 256 keeps it on the non-async one.
    {128, "n", 0.2f, 1024, "t:128,30", 1},
    {256, "n", 0.2f, 1024, "t:128,30", 1},
    {256, "n", 0.0f, 1024, "b:128,30", 1},
    {256, "n", 0.0f, 1024, "t:2,0", 1},
    // num_sink_loop >= 2: sink_size wider than one KV tile
    {256, "n", 0.0f, 2048, "t:128,30,256", 0},
    {128, "e", 0.0f, 2048, "t:128,30,256", 0},
    {256, "n", 0.0f, 2048, "b:128,30,256", 0},
    // hdim 128 with plain bias, so bf16/fp16 reach the async pipeline. It carries
    // its own copy of the K/V jump, which is wrong for any sink_size, hence the
    // num_sink_loop == 1 shape here as well.
    // async
    {128, "n", 0.0f, 2048, "t:128,33,4", 0},
    // sync
    {256, "n", 0.0f, 2048, "b:128,33,4", 0}};

class SinkWindowMask : public TestWithParam<std::tuple<mode_enum, SinkWindowParam>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         SinkWindowMask,
                         Combine(ModeValues, ValuesIn(kSinkWindowParams)));

TEST_P(SinkWindowMask, DataTypeConfig)
{
    auto [mode, sink_param]                                    = GetParam();
    auto [hdim, bias_str, p_drop, seqlen, mask_str, init_sink] = sink_param;

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        2,  // batch
        2,  // nhead
        -1, // nhead_k
        {adjust_seqlen(seqlen)},
        {adjust_seqlen(seqlen)},
        adjust_hdim(hdim),
        adjust_hdim(hdim),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        0,    // scale_s
        0,    // logits_soft_cap
        def_is_v_rowmajor,
        def_lse,  // lse
        0,        // page_block_size
        false,    // use_cache_batch_idx
        bias_str, // bias_str
        p_drop,   // p_drop
        0,        // drop_seed
        0,        // drop_offset
        false,    // drop_prefs
        mask_str, // mask_str
        qscale_str,
        true, // is_rotary_interleaved
        1,    // num_splits
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,         // do_validation
        init_sink, // init_sink_value
        1,         // pack_gqa
        stream_config);
    CHECK_RESULT(result);
}

// The tiny-scale_s rows below need the sink kept out of the fp8 P quantization frame,
// which only the gfx125x qr_tdm pipeline does; every other target dispatches qr_async_vr
// and still carries the systematic OUT gain. So the suite is compiled in there alone.
#ifdef CK_TILE_TEST_FMHA_GPTOSS_SINK
// ============================================================================
// gptoss sink: one learnable logit per Q head, with no sink columns in the mask.
// It only turns kHasSink on and never adds sink tiles (qr_ks_vs.hpp:791), so
// num_sink_loop is always 0 and none of the window-jump guards SinkWindowMask
// exists for are reached. What runs instead is:
//
//   - the m pre-seed, which branches on bias type: no bias takes
//     sink_v * log2e, elementwise bias and alibi take sink_v * scale_s * log2e
//     (qr_ks_vs.hpp:326, _async.hpp:325, _tdm.hpp:357 and :1050);
//   - the LSE pre-seed, set_tile(lse, sink_v * scale_s), on the same four sites;
//   - the per-head lookup sink_ptr[i_nhead] in the kernel.
//
// lse follows def_lse, so on the fp8 family only OUT is checked. That is enough
// for the pre-seed rows, where a mis-seeded m collapses P and moves OUT, but not
// for the head-lookup rows, which move LSE alone; those are carried by fp16/bf16.
// ============================================================================

enum class gqa_kind
{
    mha,        // nhead_k == nhead
    gqa,        // ratio 4, packing left off
    gqa_packed, // ratio 4, packing requested
};

// hdim, bias_str, seqlen_q, seqlen_k, gqa, scale_s
using GptossSinkParam = std::tuple<int, std::string, int, int, gqa_kind, float>;

static const std::vector<GptossSinkParam> kGptossSinkParams = {
    // One row per branch of the sink's scale_s split, at 1024 query rows (qr_tdm's 64-row
    // tile where a data type runs qr_tdm; fp16/bf16 run qr_tdm_pingpong).
    {128, "n", 1024, 1024, gqa_kind::mha, 0.f},
    {128, "e", 1024, 1024, gqa_kind::mha, 0.f},
    {128, "a", 1024, 1024, gqa_kind::mha, 0.f},
    // 2048 query rows: qr_tdm's 128-row tile, the prefill path of FmhaFwdKernel, which
    // carries a copy of the sink handling. Every init_sink=1 row in kSinkWindowParams is
    // 1024 rows long.
    {128, "n", 2048, 2048, gqa_kind::mha, 0.f},
    {128, "e", 2048, 2048, gqa_kind::mha, 0.f},
    // hdim 256 has no qr_tdm instance, so this keeps qr/qr_async covered.
    {256, "n", 1024, 1024, gqa_kind::mha, 0.f},
    // The kernel reads sink_ptr[i_nhead]. Pack-GQA folds the Q heads of a group into
    // seqlen and sets nhead_q = nhead_k, so i_nhead becomes a K head while the sink is
    // one value per logical Q head. scale_s is pinned small deliberately: at the
    // default 1/sqrt(d) the other columns spread out, the sink's share of the row mass
    // falls under the 1e-4 LSE check, and the mismatch is invisible.
    //
    // The same small scale_s makes these two the fp8 regression for the sink owning the P
    // quantization frame. Let m sit on the sink and every column carries the same
    // exp(s - sink) != 1 rather than an exactly representable 1.0; gemm_1 multiplies those
    // rounded weights while l sums the unrounded ones, so the shared factor does not divide
    // out and lands on OUT as a per-head gain.
    {128, "n", 1024, 1024, gqa_kind::gqa, 3e-6f},
    {128, "n", 1024, 1024, gqa_kind::gqa_packed, 3e-6f},
};

class GptossSink : public TestWithParam<std::tuple<mode_enum, GptossSinkParam>>
{
};

INSTANTIATE_TEST_SUITE_P(TestCkTileFmhaFwd,
                         GptossSink,
                         Combine(ModeValues, ValuesIn(kGptossSinkParams)));

TEST_P(GptossSink, DataTypeConfig)
{
    auto [mode, sink_param]                                 = GetParam();
    auto [hdim, bias_str, seqlen_q, seqlen_k, gqa, scale_s] = sink_param;

    const int nhead_k  = (gqa == gqa_kind::mha ? -1 : 1);
    const int pack_gqa = (gqa == gqa_kind::gqa_packed ? 1 : 0);

    auto result = fmha_fwd_run<DataTypeConfig>(
        mode,
        2, // batch
        4, // nhead
        nhead_k,
        {adjust_seqlen(seqlen_q)},
        {adjust_seqlen(seqlen_k)},
        adjust_hdim(hdim),
        adjust_hdim(hdim),
        0,    // seqlen_knew
        {-1}, // seqlen_qpads
        {-1}, // seqlen_kpads
        {},   // q_eff_lens_per_batch
        {},   // kv_eff_lens_per_batch
        0,    // rotary_dim
        true, // i_perm
        true, // o_perm
        scale_s,
        0, // logits_soft_cap
        def_is_v_rowmajor,
        def_lse,
        0,        // page_block_size
        false,    // use_cache_batch_idx
        bias_str, // bias_str
        0.0f,     // p_drop
        0,        // drop_seed
        0,        // drop_offset
        false,    // drop_prefs
        "0",      // mask_str
        qscale_str,
        true, // is_rotary_interleaved
        1,    // num_splits
        init_method,
        static_cast<uint32_t>(ck_tile::EnvValue(CK_TILE_ENV(CK_TILE_TEST_SEED))),
        1,        // do_validation
        1,        // init_sink_value
        pack_gqa, // pack_gqa
        stream_config);
    CHECK_RESULT(result);
}
#endif

// ============================================================================
// Host-only unit tests for fmha_batch_prefill_select_kv_load_mode() (in
// fmha_fwd.hpp). Guards ROCm/aiter#3824: when page_block_size < kN0 the paged-KV
// gather uses one SRD whose signed int32 voffset spans the whole K (or V) pool,
// so base[31:0] + pool_bytes silently wraps once it crosses INT32_MAX (~2GB) -
// even for sub-2GB pools placed high in the VA space.
// ============================================================================

namespace {

using ck_tile::BlockAttentionKVCacheLoadModeEnum;

constexpr auto kBuffer = BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD;
constexpr auto kGlobal = BlockAttentionKVCacheLoadModeEnum::GLOBAL_LOAD_LDS;

// The selector only reads the low 32 bits of the base VA; it never dereferences.
const void* as_ptr(std::uint64_t va) { return reinterpret_cast<const void*>(va); }

// Same low-32 base and single stride for both K and V.
BlockAttentionKVCacheLoadModeEnum select(ck_tile::index_t page_block_size,
                                         ck_tile::index_t kN0,
                                         ck_tile::index_t num_total_pages,
                                         ck_tile::index_t batch_stride,
                                         ck_tile::index_t element_bytes,
                                         std::uint64_t base_va)
{
    return fmha_batch_prefill_select_kv_load_mode(page_block_size,
                                                  kN0,
                                                  num_total_pages,
                                                  batch_stride,
                                                  batch_stride,
                                                  element_bytes,
                                                  as_ptr(base_va),
                                                  as_ptr(base_va));
}

} // namespace

// Fast path: page >= kN0 rebases the SRD per page, so BUFFER_LOAD is always safe
// regardless of base VA or pool size.
TEST(FmhaBatchPrefillKvLoadMode, PageGeKN0_AlwaysBufferLoad)
{
    const std::uint64_t high_base = 0xF000'0000ULL; // ~3.75GB low32
    EXPECT_EQ(select(256, 128, 1'000'000, 256, 2, high_base), kBuffer);
    EXPECT_EQ(select(128, 128, 1'000'000, 256, 2, high_base), kBuffer);
}

// Core boundary: base + pool == INT32_MAX stays BUFFER_LOAD (strictly-greater
// comparison); one byte more flips to GLOBAL_LOAD_LDS.
TEST(FmhaBatchPrefillKvLoadMode, ExactInt32MaxBoundary)
{
    // sum == INT32_MAX -> BUFFER_LOAD.
    EXPECT_EQ(select(32, 128, 1, INT32_MAX, 1, 0x0ULL), kBuffer);
    // sum == INT32_MAX + 1 -> GLOBAL_LOAD_LDS.
    EXPECT_EQ(select(32, 128, 1, INT32_MAX, 1, 0x1ULL), kGlobal);
}

// The #3824 regression: a sub-2GB pool that is safe at a low base faults when
// the allocator places it high in the VA space (the (2GB,4GB] danger band a
// naive 0xFFFFFFFF/4GB check would miss).
TEST(FmhaBatchPrefillKvLoadMode, SubTwoGiBPool_HighBaseTipsOverflow)
{
    const ck_tile::index_t pages = 500'000, stride = 256, ebytes = 2;
    const auto pool = static_cast<std::uint64_t>(pages) * stride * ebytes; // ~244MB < 2GB
    EXPECT_EQ(select(32, 128, pages, stride, ebytes, 0x0010'0000ULL), kBuffer);
    const std::uint64_t high_base = 0x8000'0000ULL - pool / 2; // sum lands above 2GB
    EXPECT_EQ(select(32, 128, pages, stride, ebytes, high_base), kGlobal);
}

// K and V are allocated independently: either one overflowing forces
// GLOBAL_LOAD_LDS; neither overflowing stays BUFFER_LOAD.
TEST(FmhaBatchPrefillKvLoadMode, PerTensorIndependence)
{
    const ck_tile::index_t pages = 500'000, ebytes = 2;
    const std::uint64_t high = 0x8000'0000ULL - 0x0800'0000ULL; // near 2GB
    const std::uint64_t low  = 0x0010'0000ULL;

    // Only K overflows.
    EXPECT_EQ(fmha_batch_prefill_select_kv_load_mode(
                  32, 128, pages, 512, 1, ebytes, as_ptr(high), as_ptr(low)),
              kGlobal);
    // Only V overflows.
    EXPECT_EQ(fmha_batch_prefill_select_kv_load_mode(
                  32, 128, pages, 1, 512, ebytes, as_ptr(low), as_ptr(high)),
              kGlobal);
    // Neither overflows.
    EXPECT_EQ(fmha_batch_prefill_select_kv_load_mode(
                  32, 128, pages, 1, 1, ebytes, as_ptr(low), as_ptr(low)),
              kBuffer);
}

// Scattered 1D paged KV (page_size=1 LINEAR + SGLANG_PAGE_TABLE_1D): the page
// table holds arbitrary physical-page indices into the whole KV pool, so
// num_total_pages does not bound the per-page voffset and the signed int32 SRD
// offset can wrap independently of base[31:0] + pool_bytes. Single-token pages
// (page_block_size == 1) must always take GLOBAL_LOAD_LDS, even when the
// address-overflow check alone would keep BUFFER_LOAD.
TEST(FmhaBatchPrefillKvLoadMode, SinglePageAlwaysGlobalLoad)
{
    // Low base, tiny in-bounds pool: the #9214 overflow check alone would pick
    // BUFFER_LOAD, but a single-token page must be routed to GLOBAL_LOAD_LDS.
    EXPECT_EQ(select(1, 128, 1'000, 64, 2, 0x0010'0000ULL), kGlobal);
    // A >1 sub-tile page with the same in-bounds address keeps the BUFFER_LOAD
    // fast path: the guard is scoped to page_block_size == 1 and does not regress
    // the cases #9214 already handles.
    EXPECT_EQ(select(32, 128, 1'000, 64, 2, 0x0010'0000ULL), kBuffer);
}

// ============================================================================
// Targeted gfx1250 D128 M128xN256 hybrid inline-ASM qr_tdm_asm head-cluster
// (hc4/hc2 TDM multicast and hc1 fallback) GPU verification (BF16/FP16).
// ============================================================================
namespace {

struct M256Hc4TestCase
{
    const char* label;
    bool is_group_mode;
    int nhead_q;
    int nhead_k;
    std::vector<int> seqlen_q;
    std::vector<int> seqlen_k;
    mask_enum mask_type;
    int window_size_left;
    int window_size_right;
    bool has_lse;
    bool expect_hc4;
    bool is_batch_bshd                 = false;
    const char* expected_tile_override = nullptr;
    std::uint8_t expected_cluster_size = 0;
    std::uint8_t expected_cluster_q    = 1;
    bool high_score_spread             = false;
};

template <typename TypeConfig>
void RunQrTdmSchedM256Hc4Case(const M256Hc4TestCase& c)
{
    using QDataType = typename FmhaFwdTypeConfig<TypeConfig>::QDataType;
    using ODataType = typename FmhaFwdTypeConfig<TypeConfig>::ODataType;

    constexpr int kDim = 128;
    const int batch    = static_cast<int>(c.seqlen_q.size());
    ASSERT_EQ(batch, static_cast<int>(c.seqlen_k.size()));
    ASSERT_GT(batch, 0);
    ASSERT_EQ(c.nhead_q % c.nhead_k, 0);
    const int ratio = c.nhead_q / c.nhead_k;

    const std::string dtype_str = std::is_same_v<TypeConfig, FmhaFwdFp16> ? "fp16" : "bf16";
    const float scale_s         = 1.0f / std::sqrt(static_cast<float>(kDim));

    int total_q = 0;
    int total_k = 0;
    int max_sq  = 0;
    std::vector<int32_t> seqstart_q(static_cast<std::size_t>(batch) + 1, 0);
    std::vector<int32_t> seqstart_k(static_cast<std::size_t>(batch) + 1, 0);
    for(int b = 0; b < batch; ++b)
    {
        total_q += c.seqlen_q[static_cast<std::size_t>(b)];
        total_k += c.seqlen_k[static_cast<std::size_t>(b)];
        max_sq = std::max(max_sq, c.seqlen_q[static_cast<std::size_t>(b)]);
        seqstart_q[static_cast<std::size_t>(b + 1)] = total_q;
        seqstart_k[static_cast<std::size_t>(b + 1)] = total_k;
    }

    const std::size_t q_elems   = static_cast<std::size_t>(total_q) * c.nhead_q * kDim;
    const std::size_t kv_elems  = static_cast<std::size_t>(total_k) * c.nhead_k * kDim;
    const std::size_t lse_elems = static_cast<std::size_t>(total_q) * c.nhead_q;

    // Distinct deterministic per-(batch, head, token, dim) values so any cross-head or
    // multicast cluster-rank misrouting produces a large numerical mismatch.
    // Q/K use [-2.0, +1.875] (score std ~1.33) so softmax peaks sharply even at K=16K..32K.
    auto make_val = [](std::uint64_t seed, float step) -> QDataType {
        seed ^= seed >> 33;
        seed *= 0xff51afd7ed558ccdULL;
        seed ^= seed >> 33;
        seed *= 0xc4ceb9fe1a85ec53ULL;
        seed ^= seed >> 33;
        const int bucket = static_cast<int>(seed & 31ULL) - 16;
        return ck_tile::type_convert<QDataType>(static_cast<float>(bucket) * step);
    };

    auto q_idx = [&](int b, int h, int s, int d) -> std::size_t {
        if(c.is_group_mode)
        {
            const std::size_t tok =
                static_cast<std::size_t>(seqstart_q[static_cast<std::size_t>(b)] + s);
            return (tok * static_cast<std::size_t>(c.nhead_q) + static_cast<std::size_t>(h)) *
                       kDim +
                   static_cast<std::size_t>(d);
        }
        const std::size_t sq = static_cast<std::size_t>(c.seqlen_q[0]);
        if(c.is_batch_bshd)
        {
            return (((static_cast<std::size_t>(b) * sq + static_cast<std::size_t>(s)) *
                     static_cast<std::size_t>(c.nhead_q)) +
                    static_cast<std::size_t>(h)) *
                       kDim +
                   static_cast<std::size_t>(d);
        }
        return ((static_cast<std::size_t>(b) * static_cast<std::size_t>(c.nhead_q) +
                 static_cast<std::size_t>(h)) *
                    sq +
                static_cast<std::size_t>(s)) *
                   kDim +
               static_cast<std::size_t>(d);
    };
    auto kv_idx = [&](int b, int hk, int s, int d) -> std::size_t {
        if(c.is_group_mode)
        {
            const std::size_t tok =
                static_cast<std::size_t>(seqstart_k[static_cast<std::size_t>(b)] + s);
            return (tok * static_cast<std::size_t>(c.nhead_k) + static_cast<std::size_t>(hk)) *
                       kDim +
                   static_cast<std::size_t>(d);
        }
        const std::size_t sk = static_cast<std::size_t>(c.seqlen_k[0]);
        if(c.is_batch_bshd)
        {
            return (((static_cast<std::size_t>(b) * sk + static_cast<std::size_t>(s)) *
                     static_cast<std::size_t>(c.nhead_k)) +
                    static_cast<std::size_t>(hk)) *
                       kDim +
                   static_cast<std::size_t>(d);
        }
        return ((static_cast<std::size_t>(b) * static_cast<std::size_t>(c.nhead_k) +
                 static_cast<std::size_t>(hk)) *
                    sk +
                static_cast<std::size_t>(s)) *
                   kDim +
               static_cast<std::size_t>(d);
    };
    auto lse_idx = [&](int b, int h, int s) -> std::size_t {
        if(c.is_group_mode)
        {
            return static_cast<std::size_t>(h) * static_cast<std::size_t>(total_q) +
                   static_cast<std::size_t>(seqstart_q[static_cast<std::size_t>(b)] + s);
        }
        const std::size_t sq = static_cast<std::size_t>(c.seqlen_q[0]);
        return (static_cast<std::size_t>(b) * static_cast<std::size_t>(c.nhead_q) +
                static_cast<std::size_t>(h)) *
                   sq +
               static_cast<std::size_t>(s);
    };

    std::vector<QDataType> q_host(q_elems);
    std::vector<QDataType> k_host(kv_elems);
    std::vector<QDataType> v_host(kv_elems);
    for(int b = 0; b < batch; ++b)
    {
        const int sq = c.seqlen_q[static_cast<std::size_t>(b)];
        const int sk = c.seqlen_k[static_cast<std::size_t>(b)];
        for(int h = 0; h < c.nhead_q; ++h)
            for(int s = 0; s < sq; ++s)
                for(int d = 0; d < kDim; ++d)
                    q_host[q_idx(b, h, s, d)] = make_val(
                        0x100000001ULL + static_cast<std::uint64_t>(b) * 1000003ULL +
                            static_cast<std::uint64_t>(h) * 65537ULL +
                            static_cast<std::uint64_t>(s) * 257ULL + static_cast<std::uint64_t>(d),
                        0.125f);
        for(int hk = 0; hk < c.nhead_k; ++hk)
            for(int s = 0; s < sk; ++s)
                for(int d = 0; d < kDim; ++d)
                {
                    const std::uint64_t base = static_cast<std::uint64_t>(b) * 1000003ULL +
                                               static_cast<std::uint64_t>(hk) * 65537ULL +
                                               static_cast<std::uint64_t>(s) * 257ULL +
                                               static_cast<std::uint64_t>(d);
                    k_host[kv_idx(b, hk, s, d)] = make_val(0x200000002ULL + base, 0.125f);
                    v_host[kv_idx(b, hk, s, d)] = make_val(0x300000003ULL + base, 0.03125f);
                }
    }

    auto build_sampled_rows = [](int sq) {
        std::vector<int> rows;
        const std::array<int, 21> candidates{0,          63,       127,   128,   255,        256,
                                             384,        399,      400,   511,   sq / 2 - 1, sq / 2,
                                             sq / 2 + 1, 16383,    16384, 16511, 16512,      16639,
                                             16640,      sq - 256, sq - 1};
        for(int r : candidates)
            if(0 <= r && r < sq && std::find(rows.begin(), rows.end(), r) == rows.end())
                rows.push_back(r);
        return rows;
    };

    // Strengthen sliding-window left-edge sensitivity (including BF16 without LSE): plant a
    // high-score, distinct-V poison key immediately outside the left window (k_lo - 1) for a
    // sampled row with a partial left-edge K tile so any left-mask leak moves O by ~4.0.
    if(c.mask_type != mask_enum::no_mask && c.window_size_left >= 0)
    {
        for(int b = 0; b < batch; ++b)
        {
            const int sq        = c.seqlen_q[static_cast<std::size_t>(b)];
            const int sk        = c.seqlen_k[static_cast<std::size_t>(b)];
            const int alignment = (c.mask_type == mask_enum::mask_bottom_right) ? (sk - sq) : 0;
            const auto rows     = build_sampled_rows(sq);
            int target_row      = -1;
            int target_k_lo     = -1;
            for(int q_row : rows)
            {
                const int k_lo = std::max(0, q_row + alignment - c.window_size_left);
                if(k_lo > 0 && k_lo < sk)
                {
                    if(target_row < 0 || (k_lo % 256 != 0 && target_k_lo % 256 == 0))
                    {
                        target_row  = q_row;
                        target_k_lo = k_lo;
                    }
                }
            }
            if(target_row >= 0)
            {
                const int k_poison = target_k_lo - 1;
                for(int hk = 0; hk < c.nhead_k; ++hk)
                    for(int d = 0; d < kDim; ++d)
                    {
                        k_host[kv_idx(b, hk, k_poison, d)] = ck_tile::type_convert<QDataType>(2.0f);
                        v_host[kv_idx(b, hk, k_poison, d)] = ck_tile::type_convert<QDataType>(4.0f);
                    }
                for(int h = 0; h < c.nhead_q; ++h)
                    for(int d = 0; d < 120; ++d)
                        q_host[q_idx(b, h, target_row, d)] = ck_tile::type_convert<QDataType>(1.0f);
            }
        }
    }

    // High score-spread RowMax overflow stress: plant +90.5 mid-sequence and +181.0 late-sequence
    // score jumps so any stale RowMax overflows exp(s - old_m) to +inf/NaN while exact RowMax
    // produces finite O = v[k_late] and LSE = +181.0.
    if(c.high_score_spread)
    {
        for(int b = 0; b < batch; ++b)
        {
            const int sq    = c.seqlen_q[static_cast<std::size_t>(b)];
            const int sk    = c.seqlen_k[static_cast<std::size_t>(b)];
            const int k_mid = std::max(0, sk / 2 - 7);
            const int k_end = std::max(0, sk - 1);
            for(int hk = 0; hk < c.nhead_k; ++hk)
                for(int d = 0; d < kDim; ++d)
                {
                    k_host[kv_idx(b, hk, k_mid, d)] = ck_tile::type_convert<QDataType>(2.0f);
                    k_host[kv_idx(b, hk, k_end, d)] = ck_tile::type_convert<QDataType>(4.0f);
                    v_host[kv_idx(b, hk, k_end, d)] =
                        ck_tile::type_convert<QDataType>((d & 1) ? -0.25f : 0.75f);
                }
            for(int h = 0; h < c.nhead_q; ++h)
                for(int q_row : build_sampled_rows(sq))
                    for(int d = 0; d < kDim; ++d)
                        q_host[q_idx(b, h, q_row, d)] = ck_tile::type_convert<QDataType>(4.0f);
        }
    }

    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    std::vector<ODataType> o_host(q_elems, ck_tile::type_convert<ODataType>(nan_val));
    std::vector<float> lse_host(lse_elems, nan_val);

    ck_tile::DeviceMem q_dev(q_elems * sizeof(QDataType));
    ck_tile::DeviceMem k_dev(kv_elems * sizeof(QDataType));
    ck_tile::DeviceMem v_dev(kv_elems * sizeof(QDataType));
    ck_tile::DeviceMem o_dev(q_elems * sizeof(ODataType));
    ck_tile::DeviceMem lse_dev(lse_elems * sizeof(float));
    ck_tile::DeviceMem seqstart_q_dev(seqstart_q.size() * sizeof(int32_t));
    ck_tile::DeviceMem seqstart_k_dev(seqstart_k.size() * sizeof(int32_t));
    q_dev.ToDevice(q_host.data());
    k_dev.ToDevice(k_host.data());
    v_dev.ToDevice(v_host.data());
    o_dev.ToDevice(o_host.data());
    lse_dev.ToDevice(lse_host.data());
    seqstart_q_dev.ToDevice(seqstart_q.data());
    seqstart_k_dev.ToDevice(seqstart_k.data());

    std::string selected_kernel;
    fmha_fwd_args args{};
    args.selected_kernel_name = &selected_kernel;
    args.q_ptr                = q_dev.GetDeviceBuffer();
    args.k_ptr                = k_dev.GetDeviceBuffer();
    args.v_ptr                = v_dev.GetDeviceBuffer();
    args.o_ptr                = o_dev.GetDeviceBuffer();
    args.lse_ptr              = c.has_lse ? lse_dev.GetDeviceBuffer() : nullptr;
    args.seqstart_q_ptr       = c.is_group_mode ? seqstart_q_dev.GetDeviceBuffer() : nullptr;
    args.seqstart_k_ptr       = c.is_group_mode ? seqstart_k_dev.GetDeviceBuffer() : nullptr;
    args.seqlen_q             = c.is_group_mode ? total_q : c.seqlen_q[0];
    args.seqlen_k             = c.is_group_mode ? total_k : c.seqlen_k[0];
    args.batch                = batch;
    args.max_seqlen_q         = max_sq;
    args.hdim_q               = kDim;
    args.hdim_v               = kDim;
    args.nhead_q              = c.nhead_q;
    args.nhead_k              = c.nhead_k;
    args.num_head_q_total     = c.nhead_q;
    args.scale_s              = scale_s;
    args.window_size_left     = c.window_size_left;
    args.window_size_right    = c.window_size_right;
    args.mask_type            = static_cast<ck_tile::index_t>(c.mask_type);
    if(c.is_group_mode)
    {
        args.stride_q         = c.nhead_q * kDim;
        args.stride_k         = c.nhead_k * kDim;
        args.stride_v         = c.nhead_k * kDim;
        args.stride_o         = c.nhead_q * kDim;
        args.nhead_stride_q   = kDim;
        args.nhead_stride_k   = kDim;
        args.nhead_stride_v   = kDim;
        args.nhead_stride_o   = kDim;
        args.nhead_stride_lse = total_q;
    }
    else
    {
        const int sq = c.seqlen_q[0];
        const int sk = c.seqlen_k[0];
        if(c.is_batch_bshd)
        {
            args.stride_q       = c.nhead_q * kDim;
            args.stride_k       = c.nhead_k * kDim;
            args.stride_v       = c.nhead_k * kDim;
            args.stride_o       = c.nhead_q * kDim;
            args.nhead_stride_q = kDim;
            args.nhead_stride_k = kDim;
            args.nhead_stride_v = kDim;
            args.nhead_stride_o = kDim;
        }
        else
        {
            args.stride_q       = kDim;
            args.stride_k       = kDim;
            args.stride_v       = kDim;
            args.stride_o       = kDim;
            args.nhead_stride_q = sq * kDim;
            args.nhead_stride_k = sk * kDim;
            args.nhead_stride_v = sk * kDim;
            args.nhead_stride_o = sq * kDim;
        }
        args.nhead_stride_lse = sq;
        args.batch_stride_q   = c.nhead_q * sq * kDim;
        args.batch_stride_k   = c.nhead_k * sk * kDim;
        args.batch_stride_v   = c.nhead_k * sk * kDim;
        args.batch_stride_o   = c.nhead_q * sq * kDim;
        args.batch_stride_lse = c.nhead_q * sq;
    }

    fmha_fwd_traits traits{};
    traits.hdim_q        = kDim;
    traits.hdim_v        = kDim;
    traits.data_type     = dtype_str;
    traits.is_group_mode = c.is_group_mode;
    traits.is_v_rowmajor = true;
    traits.mask_type     = c.mask_type;
    traits.bias_type     = bias_enum::no_bias;
    traits.has_lse       = c.has_lse;
    traits.qscale_type   = quant_scale_enum::no_scale;

    const float rc = fmha_fwd(traits, args, ck_tile::stream_config{nullptr, false});
    ASSERT_GE(rc, 0.0f) << c.label << ": fmha_fwd failed";
    ASSERT_EQ(hipGetLastError(), hipSuccess) << c.label;
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess) << c.label;

    EXPECT_NE(selected_kernel.find("_qr_tdm_asm_"), std::string::npos)
        << c.label << ": " << selected_kernel;
    const bool expect_hc4_effective = c.expect_hc4 && (ck_tile::get_max_cluster_size() >= 4);
    const char* expected_tile =
        c.expected_tile_override != nullptr ? c.expected_tile_override : "b128x256";
    EXPECT_NE(selected_kernel.find(expected_tile), std::string::npos)
        << c.label << ": " << selected_kernel;
    if(expect_hc4_effective)
    {
        EXPECT_NE(selected_kernel.find("_hc4_qr_tdm_asm_"), std::string::npos)
            << c.label << ": " << selected_kernel;
        const bool is_m128n256      = (std::string_view(expected_tile) == "b128x256");
        const auto [num_cus, _xccs] = ck_tile::GetFmhaFwdCuXccTopology();
        const bool dq =
            is_m128n256 && ck_tile::CanUseFmhaFwdAsmDoubleQ(
                               true, batch, c.nhead_q, max_sq, kDim, 128, 128, false, num_cus);
        const auto shape =
            ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                  is_m128n256,
                                                  !is_m128n256,
                                                  c.is_group_mode,
                                                  c.mask_type != mask_enum::no_mask,
                                                  c.nhead_q,
                                                  ratio,
                                                  max_sq,
                                                  c.is_group_mode ? 0 : c.seqlen_k[0],
                                                  128,
                                                  dq,
                                                  c.is_group_mode,
                                                  c.is_group_mode,
                                                  c.window_size_left,
                                                  c.window_size_right,
                                                  c.mask_type == mask_enum::mask_top_left,
                                                  c.mask_type == mask_enum::mask_bottom_right,
                                                  ck_tile::GetFmhaFwdMaxClusterSize());
        const std::uint8_t exp_csz = (c.expected_cluster_size > 0) ? c.expected_cluster_size : 4u;
        EXPECT_EQ(shape.cluster_size, exp_csz) << c.label << ": " << selected_kernel;
        EXPECT_EQ(shape.cluster_q, c.expected_cluster_q) << c.label << ": " << selected_kernel;
    }
    else
    {
        EXPECT_EQ(selected_kernel.find("_hc4_"), std::string::npos)
            << c.label << ": " << selected_kernel;
    }

    o_dev.FromDevice(o_host.data());
    if(c.has_lse)
        lse_dev.FromDevice(lse_host.data());

    // Full-tensor non-finite scan across ALL written O (and LSE) elements so any skipped
    // workgroup or mis-mapped query tile outside the sampled rows fails immediately.
    for(std::size_t i = 0; i < o_host.size(); ++i)
    {
        ASSERT_TRUE(std::isfinite(ck_tile::type_convert<float>(o_host[i])))
            << c.label << ": non-finite O at flat index " << i;
    }
    if(c.has_lse)
    {
        for(int b = 0; b < batch; ++b)
        {
            const int sq        = c.seqlen_q[static_cast<std::size_t>(b)];
            const int sk        = c.seqlen_k[static_cast<std::size_t>(b)];
            const int alignment = (c.mask_type == mask_enum::mask_bottom_right) ? (sk - sq) : 0;
            for(int h = 0; h < c.nhead_q; ++h)
            {
                for(int q_row = 0; q_row < sq; ++q_row)
                {
                    int k_lo = 0;
                    int k_hi = sk;
                    if(c.mask_type != mask_enum::no_mask)
                    {
                        const int center = q_row + alignment;
                        if(c.window_size_left >= 0)
                            k_lo = std::max(0, center - c.window_size_left);
                        if(c.window_size_right >= 0)
                            k_hi = std::min(sk, center + c.window_size_right + 1);
                    }
                    const float got_lse = lse_host[lse_idx(b, h, q_row)];
                    if(k_lo < k_hi)
                        ASSERT_TRUE(std::isfinite(got_lse))
                            << c.label << ": non-finite LSE b=" << b << " h=" << h
                            << " row=" << q_row << " got=" << got_lse;
                    else
                        ASSERT_TRUE(std::isinf(got_lse) && got_lse < 0.0f)
                            << c.label << ": empty-KV LSE not -inf b=" << b << " h=" << h
                            << " row=" << q_row << " got=" << got_lse;
                }
            }
        }
    }

    const auto [rtol_d, atol_d] = get_elimit<TypeConfig>("uf");
    const float rtol            = static_cast<float>(rtol_d);
    const float atol            = static_cast<float>(atol_d);
    const float lse_tol         = std::is_same_v<TypeConfig, FmhaFwdFp16> ? 2e-3f : 2e-2f;

    // Sampled-row exact FP32 online-softmax check across EVERY query head (all 4 cluster ranks
    // and across multiple clusters when R=8) covering tile boundaries, partial tails, and the
    // exact SWA left-edge transition computed by block_masking::compute_attention_tile_mask_range.
    for(int b = 0; b < batch; ++b)
    {
        const int sq = c.seqlen_q[static_cast<std::size_t>(b)];
        const int sk = c.seqlen_k[static_cast<std::size_t>(b)];
        if(sq <= 0)
            continue;
        const std::vector<int> rows = build_sampled_rows(sq);

        const int alignment = (c.mask_type == mask_enum::mask_bottom_right) ? (sk - sq) : 0;
        for(int h = 0; h < c.nhead_q; ++h)
        {
            const int hk = h / ratio;
            for(int q_row : rows)
            {
                int k_lo = 0;
                int k_hi = sk;
                if(c.mask_type != mask_enum::no_mask)
                {
                    const int center = q_row + alignment;
                    if(c.window_size_left >= 0)
                        k_lo = std::max(0, center - c.window_size_left);
                    if(c.window_size_right >= 0)
                        k_hi = std::min(sk, center + c.window_size_right + 1);
                }
                std::array<float, kDim> o_ref{};
                float max_s   = -std::numeric_limits<float>::infinity();
                float sum_exp = 0.0f;
                if(k_lo < k_hi)
                {
                    std::vector<float> scores(static_cast<std::size_t>(k_hi - k_lo));
                    for(int k_col = k_lo; k_col < k_hi; ++k_col)
                    {
                        float acc = 0.0f;
                        for(int d = 0; d < kDim; ++d)
                        {
                            acc += ck_tile::type_convert<float>(q_host[q_idx(b, h, q_row, d)]) *
                                   ck_tile::type_convert<float>(k_host[kv_idx(b, hk, k_col, d)]);
                        }
                        const float s                                  = acc * scale_s;
                        scores[static_cast<std::size_t>(k_col - k_lo)] = s;
                        max_s                                          = std::max(max_s, s);
                    }
                    for(int k_col = k_lo; k_col < k_hi; ++k_col)
                    {
                        const float p =
                            std::exp(scores[static_cast<std::size_t>(k_col - k_lo)] - max_s);
                        sum_exp += p;
                        for(int d = 0; d < kDim; ++d)
                        {
                            o_ref[static_cast<std::size_t>(d)] +=
                                p * ck_tile::type_convert<float>(v_host[kv_idx(b, hk, k_col, d)]);
                        }
                    }
                    const float inv_sum = 1.0f / sum_exp;
                    for(int d = 0; d < kDim; ++d)
                        o_ref[static_cast<std::size_t>(d)] *= inv_sum;
                }

                for(int d = 0; d < kDim; ++d)
                {
                    const float got = ck_tile::type_convert<float>(o_host[q_idx(b, h, q_row, d)]);
                    const float ref = o_ref[static_cast<std::size_t>(d)];
                    ASSERT_TRUE(std::isfinite(got))
                        << c.label << " b=" << b << " h=" << h << " row=" << q_row << " d=" << d;
                    const float tol = atol + rtol * std::max(std::abs(got), std::abs(ref));
                    ASSERT_LE(std::abs(got - ref), tol)
                        << c.label << " b=" << b << " h=" << h << " row=" << q_row << " d=" << d
                        << " got=" << got << " ref=" << ref;
                }
                if(c.has_lse)
                {
                    const float got_lse = lse_host[lse_idx(b, h, q_row)];
                    if(k_lo < k_hi)
                    {
                        const float ref_lse = max_s + std::log(sum_exp);
                        ASSERT_TRUE(std::isfinite(got_lse))
                            << c.label << " LSE b=" << b << " h=" << h << " row=" << q_row;
                        ASSERT_LE(std::abs(got_lse - ref_lse), lse_tol)
                            << c.label << " LSE b=" << b << " h=" << h << " row=" << q_row
                            << " got=" << got_lse << " ref=" << ref_lse;
                    }
                    else
                    {
                        ASSERT_TRUE(std::isinf(got_lse) && got_lse < 0.0f)
                            << c.label << " masked LSE b=" << b << " h=" << h << " row=" << q_row
                            << " got=" << got_lse;
                    }
                }
            }
        }
    }
}

} // namespace

TEST(TestCkTileFmhaFwd, QrTdmSchedM128N256HeadClusterAndCausal)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported() ||
           ck_tile::get_device_name().compare(0, 7, "gfx1250") != 0)
            GTEST_SKIP() << "gfx1250 D128 M128xN256 qr_tdm_asm hc4 test requires gfx1250";
        EXPECT_GE(ck_tile::get_max_cluster_size(), 4)
            << "gfx1250 runtime must report cluster size >= 4 for M128xN256 hc4";

        const std::vector<M256Hc4TestCase> cases = {
            // GQA R=4 and R=8 dense (odd & even K, with/without LSE) -> _hc4.
            {"BatchDenseR4OddKNoLse",
             false,
             4,
             1,
             {8192, 8192},
             {16385, 16385},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             true},
            {"BatchDenseR8Lse",
             false,
             8,
             1,
             {8192},
             {16384},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             true},
            // Dense MHA (R=1) with aligned Q (seqlen_q % 1024 == 0) and K % 256 == 0: exercises
            // default-dispatched dim3(1, 4, 1) multi-axis Q-tile multicast AND Pass-1 reverse_kv.
            {"BatchDenseMhaR1AlignedQMultiAxis",
             false,
             8,
             8,
             {8192},
             {16384},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             true,
             false,
             nullptr,
             4,
             4},
            // High score-spread RowMax overflow stress (+90.5 -> +181.0 score jumps).
            {"BatchDenseHighScoreSpreadR4Lse",
             false,
             8,
             2,
             {8192},
             {16384},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             true,
             false,
             nullptr,
             4,
             1,
             true},
            // Causal Top-Left R=4 (exercises M128xN256 ASM double-Q & cluster sync) -> _hc4.
            {"BatchCausalTopLeftR4NoLse",
             false,
             4,
             1,
             {32768},
             {32768},
             mask_enum::mask_top_left,
             -1,
             0,
             false,
             true},
            {"BatchCausalTopLeftR4Lse",
             false,
             4,
             1,
             {32768},
             {32768},
             mask_enum::mask_top_left,
             -1,
             0,
             true,
             true},
            // Causal Bottom-Right R=8 odd K -> _hc4.
            {"BatchCausalBottomRightR8OddK",
             false,
             8,
             1,
             {32768},
             {32769},
             mask_enum::mask_bottom_right,
             -1,
             0,
             false,
             true},
            // Wide SWA left-edge guard (compute_attention_tile_mask_range steady-tile transition
            // at row ~16384) -> _hc4.
            {"BatchSwaBottomRightLeftEdgeR4NoLse",
             false,
             4,
             1,
             {32768},
             {32769},
             mask_enum::mask_bottom_right,
             16384,
             0,
             false,
             true},
            {"BatchSwaTopLeftLeftEdgeR4Lse",
             false,
             4,
             1,
             {32768},
             {32769},
             mask_enum::mask_top_left,
             16384,
             0,
             true,
             true},
            // Unaligned SWA window (16450 % 256 == 66) exercising non-tile-aligned left
            // boundaries on M128xN256 ASM _hc4 with LSE stored.
            {"BatchSwaUnalignedWindowR4Lse",
             false,
             4,
             1,
             {32768},
             {32769},
             mask_enum::mask_top_left,
             16450,
             0,
             true,
             true},
            // Group-mode varlen dense R=8 exercising num_total_loop (kN=256) =
            // 1, 1, 1, 2, 2, 3, 5, 500 inside a single _hc4 cluster launch.
            {"GroupDenseVarlenLoopsR8Lse",
             true,
             8,
             1,
             {1024, 256, 300, 512, 128, 768, 64, 1024},
             {64, 128, 256, 384, 512, 640, 1152, 127936},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             true},
            // Group-mode varlen causal+SWA R=4 with alignment 0 and +127 (even & odd K-tile loops).
            {"GroupSwaVarlenR4NoLse",
             true,
             4,
             1,
             {32768, 32768},
             {32768, 32895},
             mask_enum::mask_bottom_right,
             16384,
             0,
             false,
             true},
            // Batch-mode BSHD unaligned Sq (32834 % 128 == 66) Causal Top-Left with LSE ->
            // exercises tensor_store_from_lds partial-row OOB clipping and BSHD stride on
            // M128xN256.
            {"BatchCausalBshdUnalignedQR8Lse",
             false,
             8,
             1,
             {32834},
             {32834},
             mask_enum::mask_top_left,
             -1,
             0,
             true,
             true,
             true},
            // Group-mode ragged bottom-right causal where seq 1 has Sq=500 > Sk=100: exercises
            // empty-KV cluster-barrier early exit (rows 0..383) and mixed empty+valid rows inside
            // one M128xN256 tile (rows 384..399 empty, 400..499 valid) with LSE.
            {"GroupCausalRaggedEmptyKvR4Lse",
             true,
             4,
             1,
             {65536, 500},
             {65536, 100},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             true},
            // Unmasked MHA (R=1) group-mode Dense and unaligned-Q (seqlen_q % 1024 != 0)
            // batch-mode Dense stay on unclustered hc1 M128xN256 ASM (_o1_qr_tdm_asm),
            // exercising @NOCSYNC blocks and dual-Q Pass-1 reverse_kv traversal with LSE off/on.
            {"GroupDenseMhaR1Hc1NoLse",
             true,
             8,
             8,
             {4096, 4352},
             {16384, 16385},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             false},
            {"GroupDenseMhaR1Hc1Lse",
             true,
             8,
             8,
             {4096, 4352},
             {16385, 16384},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             false},
            {"BatchDenseMhaR1UnalignedQHc1NoLse",
             false,
             8,
             8,
             {8448},
             {16385},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             false},
            {"BatchDenseMhaR1UnalignedQHc1BshdLse",
             false,
             8,
             8,
             {8448},
             {16384},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             false,
             true},
            // Last-key (k = sk - 1) high-score-spread checks across all 4 unclustered unmasked
            // M128xN256 paths (group & batch, LSE off/on) to stress forward tail RowMax and
            // dual-Q Pass-1 reverse_kv initial-tile stability.
            {"GroupDenseMhaR1Hc1LastKeyNoLse",
             true,
             8,
             8,
             {4096, 4352},
             {16384, 16385},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             false,
             false,
             nullptr,
             0,
             1,
             true},
            {"GroupDenseMhaR1Hc1LastKeyLse",
             true,
             8,
             8,
             {4096, 4352},
             {16385, 16384},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             false,
             false,
             nullptr,
             0,
             1,
             true},
            {"BatchDenseMhaR1UnalignedQHc1LastKeyNoLse",
             false,
             8,
             8,
             {8448},
             {16385},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             false,
             false,
             nullptr,
             0,
             1,
             true},
            {"BatchDenseMhaR1UnalignedQHc1BshdLastKeyLse",
             false,
             8,
             8,
             {8448},
             {16384},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             false,
             true,
             nullptr,
             0,
             1,
             true},
            // Group-mode MHA (R=1) causal stays unclustered (_o1_qr_tdm_asm) with LSE off/on
            // (512 M256 blocks >= 2*num_cus on both 96-CU and 256-CU).
            {"GroupCausalMhaR1Hc1NoLse",
             true,
             4,
             4,
             {16384, 16384},
             {16385, 16385},
             mask_enum::mask_top_left,
             -1,
             0,
             false,
             false},
            {"GroupCausalMhaR1Hc1Lse",
             true,
             4,
             4,
             {16384, 16384},
             {16385, 16385},
             mask_enum::mask_top_left,
             -1,
             0,
             true,
             false},
            // MHA (R=1) SWA and odd-K causal stay unclustered (_o1_qr_tdm_asm), while aligned
            // R=1 causal and GQA R=2 upgrade to multi-axis / hc2 cluster launch (_o1_hc4_).
            {"FallbackMhaR1Swa",
             false,
             4,
             4,
             {32768},
             {32769},
             mask_enum::mask_bottom_right,
             16384,
             0,
             false,
             false},
            {"FallbackMhaR1CausalOddK",
             false,
             4,
             4,
             {32768},
             {32769},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             false},
            {"MhaR1CausalAlignedMultiAxis",
             false,
             4,
             4,
             {32768},
             {32768},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             true,
             false,
             nullptr,
             2,
             2},
            {"GqaR2CausalHc2Upgrade",
             false,
             4,
             2,
             {32768},
             {32769},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             true,
             false,
             nullptr,
             2,
             1},
        };

        for(const auto& c : cases)
        {
            SCOPED_TRACE(c.label);
            RunQrTdmSchedM256Hc4Case<DataTypeConfig>(c);
        }
    }
    else
    {
        GTEST_SKIP() << "D128 M128xN256 ASM qr_tdm_asm hc4 test is bf16/fp16 only";
    }
}

TEST(TestCkTileFmhaFwd, QrTdmSchedM128N128HeadCluster)
{
    if constexpr(ck_tile::is_any_of<DataTypeConfig, FmhaFwdFp16, FmhaFwdBf16>::value)
    {
        if(!ck_tile::is_gfx125_supported() ||
           ck_tile::get_device_name().compare(0, 7, "gfx1250") != 0)
            GTEST_SKIP() << "gfx1250 D128 M128xN128 qr_tdm_asm hc4 test requires gfx1250";
        EXPECT_GE(ck_tile::get_max_cluster_size(), 4)
            << "gfx1250 runtime must report cluster size >= 4 for M128xN128 hc4";

        const std::vector<M256Hc4TestCase> cases = {
            // Short Dense (1K/2K, BSHD & BHSD, R=4 & R=8, unaligned K, with/without LSE) ->
            // b128x128 _o2_hc4.
            {"Batch1KDenseR8BshdNoLse",
             false,
             8,
             1,
             {1024},
             {1024},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             true,
             true,
             "b128x128"},
            {"Batch2KDenseR4BhsdOddKLse",
             false,
             4,
             1,
             {2048},
             {2053},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             true,
             false,
             "b128x128"},
            // Short Causal (1K/2K/4K, top-left & bottom-right, unaligned Q & K, LSE=0/1).
            {"Batch1KCausalTopLeftR8BshdNoLse",
             false,
             8,
             1,
             {1024},
             {1024},
             mask_enum::mask_top_left,
             -1,
             0,
             false,
             true,
             true,
             "b128x128"},
            {"Batch2KCausalBottomRightR4OddQKLse",
             false,
             4,
             1,
             {2114},
             {2115},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             true,
             true,
             "b128x128"},
            {"Batch4KCausalBottomRightR8BhsdLse",
             false,
             8,
             1,
             {4096},
             {4096},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             true,
             false,
             "b128x128"},
            // SWA 2048 (aligned and unaligned window / K, BSHD & BHSD, LSE=0/1).
            {"Batch2KSwa2048R8BshdNoLse",
             false,
             8,
             1,
             {2048},
             {2048},
             mask_enum::mask_bottom_right,
             2047,
             0,
             false,
             true,
             true,
             "b128x128"},
            {"Batch4KSwa2048UnalignedR4BshdLse",
             false,
             4,
             1,
             {4130},
             {4165},
             mask_enum::mask_top_left,
             2066,
             0,
             true,
             true,
             true,
             "b128x128"},
            // Group-mode varlen Dense & ragged empty-KV Causal (1-tile, 2-tile, 3-tile, empty-KV
            // early exit + mixed empty/valid rows within one 128-row tile) with LSE.
            // Use >= 320 M128 blocks (> 256 CUs and > 96 CUs) so group mode selects b128x128
            // instead of the low-grid b64x128 M64 group tile.
            {"GroupDenseVarlenShortR8NoLse",
             true,
             16,
             2,
             {128, 192, 256, 300, 512},
             {64, 128, 256, 384, 1025},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             true,
             false,
             "b128x128"},
            {"GroupDenseVarlenShortR8Lse",
             true,
             16,
             2,
             {128, 192, 256, 300, 512},
             {64, 128, 256, 384, 1025},
             mask_enum::no_mask,
             -1,
             -1,
             true,
             true,
             false,
             "b128x128"},
            // Unclustered batch-mode MHA (R=1) unaligned Q dense without LSE -> b128x128 _o2 hc1
            // (BH=15 stays below pingpong 2*num_cus on both 96-CU and 256-CU, and 800 rows are
            // past its grids with a CU for each query block).
            {"BatchDenseMhaR1UnalignedQNoLse",
             false,
             5,
             5,
             {800, 800, 800},
             {800, 800, 800},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             false,
             true,
             "b128x128"},
            // Multi-batch group-mode causal with BH <= num_cus routes to unclustered _o2 hc1.
            {"GroupCausalRaggedEmptyKvR4Lse",
             true,
             16,
             4,
             {2048, 500},
             {2048, 100},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             false,
             false,
             "b128x128"},
            // Companion hc4 empty-KV case: BH = 2 * 160 = 320 > 256 (>= num_cus on both 256-CU
            // and 96-CU) keeps M128xN128 _o2_hc4_qr_tdm_asm_ so the empty-KV early-exit
            // cluster_barrier path (Q=500 > K=100 under bottom-right causal) is exercised on GPU.
            {"GroupCausalRaggedEmptyKvR4Hc4Lse",
             true,
             160,
             40,
             {2048, 500},
             {2048, 100},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             true,
             false,
             "b128x128"},
            // MHA (R=1) SWA and GQA (R=2) causal fall back to unclustered _o2 b128x128;
            // aligned R=1 Dense upgrades to cluster launch (_o2_hc4).
            {"FallbackMhaR1Swa2048",
             false,
             4,
             4,
             {4096},
             {4097},
             mask_enum::mask_bottom_right,
             2047,
             0,
             false,
             false,
             true,
             "b128x128"},
            {"GqaR2Causal2KHc1Fallback",
             false,
             4,
             2,
             {2048},
             {2049},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             false,
             true,
             "b128x128"},
            {"FallbackGqaR2Causal4K",
             false,
             4,
             2,
             {4096},
             {4097},
             mask_enum::mask_bottom_right,
             -1,
             0,
             true,
             false,
             true,
             "b128x128"},
            {"MhaR1Dense1KMultiAxis",
             false,
             4,
             4,
             {1024},
             {1024},
             mask_enum::no_mask,
             -1,
             -1,
             false,
             true,
             true,
             "b128x128",
             4,
             4},
        };

        for(const auto& c : cases)
        {
            SCOPED_TRACE(c.label);
            RunQrTdmSchedM256Hc4Case<DataTypeConfig>(c);
        }
    }
    else
    {
        GTEST_SKIP() << "D128 M128xN128 qr_tdm_asm hc4 test is bf16/fp16 only";
    }
}
