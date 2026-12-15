// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// gdpa_fwd against the CPU reference on gfx1250: both kernels (the K/V-resident one and the
// rotating kernel, on small grids and on grids that fill the CUs twice over), batch and
// group mode, MHA and GQA, key lengths around a key tile and the resident limit; and the pre-norm
// kernel (the RMS norm over a row's three heads, with the Q residual and the layer norm of Q)
// around the keys a team keeps staged.

#include "gdpa_fwd_runner.hpp"

#include <hip/hip_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

int num_cus()
{
    int device = 0;
    hipDeviceProp_t props{};
    if(hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&props, device) != hipSuccess)
        return 0;
    return props.multiProcessorCount;
}

// A case against the reference. Which kernel ran is read from the selected instance's name:
// the K/V-resident one or the rotating one; `expected`, where the case is built for one of the two.
template <typename DataTypeConfig>
void run_case(gdpa_fwd_problem problem, const char* expected = nullptr)
{
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    std::string kname;
    config.selected_kernel       = &kname;
    const gdpa_fwd_result result = run_gdpa_fwd<DataTypeConfig>(problem, config);
    ASSERT_EQ(result, gdpa_fwd_result::success);
    const bool resident = kname.find("_resident_") != std::string::npos;
    const bool rotating = kname.find("_rotating_") != std::string::npos;
    EXPECT_NE(resident, rotating) << kname;
    if(expected != nullptr)
        EXPECT_NE(kname.find(expected), std::string::npos) << kname;
}

// a grid of a few batches: below the CUs, the rotating kernel's
constexpr const char* kSmallGridKernel = "_rotating_";

// The K/V-resident kernel (on a big grid) and the pre-norm kernel with the keys staged (65 to
// 128 keys, no residual) take long batches only: such a case gets twelve whole query tiles more
// in the first batch (batch mode: in every batch), which keeps the queries' last tile.
void reach_long_batch_kernels(gdpa_fwd_problem& p, bool big_grid)
{
    const int keys    = *std::max_element(p.seqlen_k.begin(), p.seqlen_k.end());
    const bool staged = p.prenorm && !p.prenorm_residual && keys > 64 && keys <= 128;
    if(big_grid || staged)
        p.seqlen_q[0] += 12 * 128;
}

// (dtype, group mode, (nhead_q, nhead_k), keys, queries, grid big enough for the resident kernel)
using Param = std::tuple<std::string, bool, std::tuple<int, int>, int, int, bool>;

class GdpaFwd : public testing::TestWithParam<Param>
{
};

TEST_P(GdpaFwd, MatchesReference)
{
    const auto [dtype, group, heads, keys, queries, big_grid] = GetParam();
    const auto [nhead_q, nhead_k]                             = heads;

    gdpa_fwd_problem p;
    p.mode    = group ? mode_enum::group : mode_enum::batch;
    p.nhead_q = nhead_q;
    p.nhead_k = nhead_k;
    // a big grid: as many batches as fill the CUs twice over, one workgroup a batch and head
    p.batch = big_grid ? (2 * num_cus() + nhead_q - 1) / nhead_q : 3;
    p.scale = 1.f / 16;
    if(group)
    {
        // jagged: the batches' lengths below the longest by up to 4 (none below 0 / 1 key)
        p.seqlen_q.clear();
        p.seqlen_k.clear();
        for(int b = 0; b < p.batch; ++b)
        {
            p.seqlen_q.push_back(b == 0 ? queries : std::max(0, queries - b % 5));
            p.seqlen_k.push_back(b == 0 ? keys : std::max(1, keys - b % 5));
        }
    }
    else
    {
        p.seqlen_q = {queries};
        p.seqlen_k = {keys};
    }
    reach_long_batch_kernels(p, big_grid);
    // (a big grid: resident up to 384 keys)
    const char* kernel = !big_grid || keys > 384 ? kSmallGridKernel : "_resident_";
    if(dtype == "fp16")
        run_case<GdpaFwdFp16>(p, kernel);
    else
        run_case<GdpaFwdBf16>(p, kernel);
}

std::string param_name(const testing::TestParamInfo<Param>& info)
{
    const auto [dtype, group, heads, keys, queries, big_grid] = info.param;
    std::ostringstream s;
    s << dtype << (group ? "_group" : "_batch") << "_h" << std::get<0>(heads) << "_"
      << std::get<1>(heads) << "_k" << keys << "_q" << queries << (big_grid ? "_big" : "_small");
    return s.str();
}

// The pre-norm block in the kernel.
// (dtype, group mode, nhead_k, keys, queries, the norms' arguments: 0, or weights, a bias,
// another eps, 2: with the block's residual (Q), 3: without it)
using PreNormParam = std::tuple<std::string, bool, int, int, int, int>;

class GdpaFwdPreNorm : public testing::TestWithParam<PreNormParam>
{
};

TEST_P(GdpaFwdPreNorm, MatchesReference)
{
    const auto [dtype, group, nhead_k, keys, queries, norm_args] = GetParam();

    gdpa_fwd_problem p;
    p.norm_weights     = norm_args != 0;
    p.prenorm_residual = norm_args == 2;
    p.norm_eps         = norm_args != 0 ? 1e-3f : 1e-5f;
    p.mode             = group ? mode_enum::group : mode_enum::batch;
    p.nhead_q          = 3; // a head a team
    p.nhead_k          = nhead_k;
    p.batch            = 5;
    p.scale            = 1.f / 16;
    p.prenorm          = true;
    if(group)
    {
        p.seqlen_q.clear();
        p.seqlen_k.clear();
        for(int b = 0; b < p.batch; ++b)
        {
            p.seqlen_q.push_back(b == 0 ? queries : std::max(0, queries - 37 * b));
            p.seqlen_k.push_back(b == 0 ? keys : std::max(1, keys - b % 5));
        }
    }
    else
    {
        p.seqlen_q = {queries};
        p.seqlen_k = {keys};
    }
    reach_long_batch_kernels(p, false);
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    std::string kname;
    config.selected_kernel       = &kname;
    const gdpa_fwd_result result = dtype == "fp16" ? run_gdpa_fwd<GdpaFwdFp16>(p, config)
                                                   : run_gdpa_fwd<GdpaFwdBf16>(p, config);
    // Two instances (which one ran is read from the name): the keys staged, and Q kept in
    // LDS, which the residual takes whatever the keys.
    ASSERT_EQ(result, gdpa_fwd_result::success);
    const std::string mode = group ? "_pssk_" : "_npad_";
    const bool kept        = kname.find("_prenorm_qkept" + mode) != std::string::npos;
    const bool staged      = kname.find("_prenorm" + mode) != std::string::npos;
    EXPECT_NE(kept, staged) << kname;
    if(norm_args == 2)
        EXPECT_TRUE(kept) << kname;
}

std::string prenorm_param_name(const testing::TestParamInfo<PreNormParam>& info)
{
    const auto [dtype, group, nhead_k, keys, queries, norm_args] = info.param;
    std::ostringstream s;
    s << dtype << (group ? "_group" : "_batch") << "_hk" << nhead_k << "_k" << keys << "_q"
      << queries
      << (norm_args == 3   ? "_args_nores"
          : norm_args == 2 ? "_args_resq"
                           : "");
    return s.str();
}

// The cases of up to a few query tiles are cheap and take every combination; the cases of more
// than a workgroup's 4096 rows (5252 queries: the CPU reference is most of the test's time)
// take the combinations of the norms on a few key counts.
const auto kPreNormDtypes = testing::Values("fp16", "bf16");

// up to 128 keys a batch (staged once) and more (rotating); one query tile, a partial one,
// several
INSTANTIATE_TEST_SUITE_P(Norms,
                         GdpaFwdPreNorm,
                         testing::Combine(kPreNormDtypes,
                                          testing::Bool(),
                                          testing::Values(3, 1),
                                          testing::Values(1, 33, 128, 129, 256, 500),
                                          testing::Values(1, 128, 300),
                                          testing::Values(0)),
                         prenorm_param_name);
INSTANTIATE_TEST_SUITE_P(NormsLongQueries,
                         GdpaFwdPreNorm,
                         testing::Combine(kPreNormDtypes,
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(128, 500),
                                          testing::Values(5252),
                                          testing::Values(0)),
                         prenorm_param_name);

// ... with weights, a bias and another eps, and no residual
INSTANTIATE_TEST_SUITE_P(NormArguments,
                         GdpaFwdPreNorm,
                         testing::Combine(kPreNormDtypes,
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(128, 500),
                                          testing::Values(300),
                                          testing::Values(3)),
                         prenorm_param_name);
INSTANTIATE_TEST_SUITE_P(NormArgumentsLongQueries,
                         GdpaFwdPreNorm,
                         testing::Combine(kPreNormDtypes,
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(500),
                                          testing::Values(5252),
                                          testing::Values(3)),
                         prenorm_param_name);

// ... the residual Q itself: a tile's Q kept in LDS for it (one tile, a partial one, several;
// keys within a key tile and many)
INSTANTIATE_TEST_SUITE_P(QResidualKept,
                         GdpaFwdPreNorm,
                         testing::Combine(kPreNormDtypes,
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(1, 33, 128, 129, 500),
                                          testing::Values(1, 128, 300),
                                          testing::Values(2)),
                         prenorm_param_name);
INSTANTIATE_TEST_SUITE_P(QResidualKeptSharedKeys,
                         GdpaFwdPreNorm,
                         testing::Combine(kPreNormDtypes,
                                          testing::Bool(),
                                          testing::Values(1),
                                          testing::Values(1, 129),
                                          testing::Values(1, 300),
                                          testing::Values(2)),
                         prenorm_param_name);
INSTANTIATE_TEST_SUITE_P(QResidualKeptLongQueries,
                         GdpaFwdPreNorm,
                         testing::Combine(kPreNormDtypes,
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(500),
                                          testing::Values(5252),
                                          testing::Values(2)),
                         prenorm_param_name);

const std::vector<std::tuple<int, int>> kHeads{{3, 3}, {4, 1}};

// the rotating kernel on a small grid; with 5252 queries (several query tiles a workgroup) on a few
// key counts
INSTANTIATE_TEST_SUITE_P(SmallGrid,
                         GdpaFwd,
                         testing::Combine(testing::Values("fp16", "bf16"),
                                          testing::Bool(),
                                          testing::ValuesIn(kHeads),
                                          testing::Values(1, 33, 256, 384, 385, 1000),
                                          testing::Values(1, 100),
                                          testing::Values(false)),
                         param_name);
INSTANTIATE_TEST_SUITE_P(SmallGridLongQueries,
                         GdpaFwd,
                         testing::Combine(testing::Values("fp16", "bf16"),
                                          testing::Bool(),
                                          testing::ValuesIn(kHeads),
                                          testing::Values(33, 1000),
                                          testing::Values(5252),
                                          testing::Values(false)),
                         param_name);

// a grid that fills the CUs twice over: resident up to 384 keys, the rotating kernel past 384
INSTANTIATE_TEST_SUITE_P(BigGrid,
                         GdpaFwd,
                         testing::Combine(testing::Values("fp16", "bf16"),
                                          testing::Bool(),
                                          testing::ValuesIn(kHeads),
                                          testing::Values(1, 33, 256, 384, 385, 1000),
                                          testing::Values(1, 100),
                                          testing::Values(true)),
                         param_name);

// group mode with a batch without keys and one without queries (O of the first all zeros)
// The arguments a call gives at run time: the activation (one a head too), the mask, the scale
// past the activation, the query heads of the fused norms. Each but the defaults runs the
// kernels' general copy.
// (dtype, fused norms, activation or "a,b,c" for a list a head, mask, out_scale, nhead_q, keys)
using RunTimeParam = std::tuple<std::string, bool, std::string, std::string, float, int, int>;

class GdpaFwdRunTime : public testing::TestWithParam<RunTimeParam>
{
};

TEST_P(GdpaFwdRunTime, MatchesReference)
{
    const auto [dtype, norms, activation, mask, out_scale, nhead_q, keys] = GetParam();

    gdpa_fwd_problem p;
    p.mode      = mode_enum::group;
    p.nhead_q   = nhead_q;
    p.batch     = 4;
    p.scale     = 1.f / 16;
    p.out_scale = out_scale;
    p.mask      = mask_info::decode(mask);
    if(activation.find(',') == std::string::npos)
        p.activation = activation;
    else
    {
        std::istringstream names(activation);
        for(std::string name; std::getline(names, name, ',');)
            p.head_activations.push_back(name);
    }
    p.prenorm  = norms;
    p.seqlen_q = {300, 1, 129, 257};
    p.seqlen_k = {keys, std::max(1, keys - 1), 64, std::max(1, keys - 37)};
    reach_long_batch_kernels(p, false);
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    EXPECT_EQ(dtype == "fp16" ? run_gdpa_fwd<GdpaFwdFp16>(p, config)
                              : run_gdpa_fwd<GdpaFwdBf16>(p, config),
              gdpa_fwd_result::success);
}

// every activation, on the keys' resident and rotating paths, without and with the norms
INSTANTIATE_TEST_SUITE_P(Activations,
                         GdpaFwdRunTime,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Bool(),
                                          testing::Values("raw",
                                                          "gelu",
                                                          "gelu_approx",
                                                          "leaky_relu",
                                                          "relu",
                                                          "fast_gelu_bf16",
                                                          "silu",
                                                          "fast_silu",
                                                          "hardswish",
                                                          "relu_square"),
                                          testing::Values("0"),
                                          testing::Values(1.f),
                                          testing::Values(3),
                                          testing::Values(100, 300)));
INSTANTIATE_TEST_SUITE_P(ActivationsFp16,
                         GdpaFwdRunTime,
                         testing::Combine(testing::Values("fp16"),
                                          testing::Bool(),
                                          testing::Values("gelu", "relu", "silu", "hardswish"),
                                          testing::Values("0"),
                                          testing::Values(0.5f),
                                          testing::Values(3),
                                          testing::Values(100, 300)));
INSTANTIATE_TEST_SUITE_P(ActivationAHead,
                         GdpaFwdRunTime,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Bool(),
                                          testing::Values("gelu,silu,fast_gelu",
                                                          "relu,fast_gelu,hardswish"),
                                          testing::Values("0", "b"),
                                          testing::Values(1.f),
                                          testing::Values(3),
                                          testing::Values(100, 300)));
// masks: causal and windows from either corner, over one key tile and over many (the key
// tiles out of a query tile's windows are left out)
INSTANTIATE_TEST_SUITE_P(Masks,
                         GdpaFwdRunTime,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Bool(),
                                          testing::Values("fast_gelu", "relu"),
                                          testing::Values("t", "b", "t:20,5", "b:200,0", "xb:255"),
                                          testing::Values(1.f),
                                          testing::Values(3),
                                          testing::Values(100, 300, 900)));
// a window bound past any batch is none (the kernels' row arithmetic stays within 32 bits)
INSTANTIATE_TEST_SUITE_P(HugeWindows,
                         GdpaFwdRunTime,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Bool(),
                                          testing::Values("fast_gelu"),
                                          testing::Values("b:64,2147483647", "t:2147483647,5"),
                                          testing::Values(1.f),
                                          testing::Values(3),
                                          testing::Values(900)));
// ... with a scale past the activation
INSTANTIATE_TEST_SUITE_P(OutScale,
                         GdpaFwdRunTime,
                         testing::Combine(testing::Values("bf16", "fp16"),
                                          testing::Bool(),
                                          testing::Values("fast_gelu", "relu"),
                                          testing::Values("0", "b"),
                                          testing::Values(0.25f),
                                          testing::Values(3),
                                          testing::Values(300)));
// the pre-norm block's query heads: fewer than a workgroup's teams, and clusters of workgroups
INSTANTIATE_TEST_SUITE_P(Heads,
                         GdpaFwdRunTime,
                         testing::Combine(testing::Values("bf16", "fp16"),
                                          testing::Values(true),
                                          testing::Values("fast_gelu"),
                                          testing::Values("0", "b:64,0"),
                                          testing::Values(1.f),
                                          testing::Values(1, 2, 4, 7, 12, 48),
                                          testing::Values(100, 300)));

// The Q encoding tables, added to Q in the kernels' run-time copy: where the keys rotate and
// where the keys stay resident (a grid that fills the CUs twice over; 384 keys are staged a part
// at a time), with another activation and a mask.
// (dtype, group mode, tables, activation, mask, keys, grid big enough for the resident kernel)
using QEncodingParam = std::tuple<std::string, bool, int, std::string, std::string, int, bool>;

class GdpaFwdQEncodings : public testing::TestWithParam<QEncodingParam>
{
};

TEST_P(GdpaFwdQEncodings, MatchesReference)
{
    const auto [dtype, group, tables, activation, mask, keys, big_grid] = GetParam();

    gdpa_fwd_problem p;
    p.mode        = group ? mode_enum::group : mode_enum::batch;
    p.nhead_q     = 3;
    p.batch       = big_grid ? (2 * num_cus() + 2) / 3 : 4;
    p.scale       = 1.f / 16;
    p.activation  = activation;
    p.mask        = mask_info::decode(mask);
    p.q_encodings = tables;
    if(group)
    {
        p.seqlen_q.clear();
        p.seqlen_k.clear();
        for(int b = 0; b < p.batch; ++b)
        {
            p.seqlen_q.push_back(b == 0 ? 300 : 300 - 43 * (b % 5));
            p.seqlen_k.push_back(b == 0 ? keys : std::max(1, keys - b % 5));
        }
    }
    else
    {
        p.seqlen_q = {300};
        p.seqlen_k = {keys};
    }
    reach_long_batch_kernels(p, big_grid);
    if(dtype == "fp16")
        run_case<GdpaFwdFp16>(p, big_grid ? nullptr : kSmallGridKernel);
    else
        run_case<GdpaFwdBf16>(p, big_grid ? nullptr : kSmallGridKernel);
}

INSTANTIATE_TEST_SUITE_P(Rotating,
                         GdpaFwdQEncodings,
                         testing::Combine(testing::Values("bf16", "fp16"),
                                          testing::Values(true),
                                          testing::Values(2),
                                          testing::Values("fast_gelu"),
                                          testing::Values("0", "b"),
                                          testing::Values(100, 900),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(Resident,
                         GdpaFwdQEncodings,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Values(true),
                                          testing::Values(1, 5),
                                          testing::Values("relu"),
                                          testing::Values("0"),
                                          testing::Values(256, 384),
                                          testing::Values(true)));
INSTANTIATE_TEST_SUITE_P(BatchMode,
                         GdpaFwdQEncodings,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Values(false),
                                          testing::Values(3),
                                          testing::Values("silu"),
                                          testing::Values("0", "t:20,5"),
                                          testing::Values(300),
                                          testing::Values(false, true)));

// Batches on shared keys (kv_batch_ptr), K and V resident: a workgroup takes a run of batches
// and the batches in a row on the same keys at once. Every 16, 21 or 32 batches on a key batch, a
// map with no two batches in a row on one (-16), a mask (a batch its own windows: no batches at
// once; from the bottom right the windows differ with the batch's queries), another activation, a Q
// encoding table.
// (dtype, kv_share, activation, mask, Q encoding tables)
using SharedKeysParam = std::tuple<std::string, int, std::string, std::string, int>;

class GdpaFwdSharedKeys : public testing::TestWithParam<SharedKeysParam>
{
};

TEST_P(GdpaFwdSharedKeys, MatchesReference)
{
    const auto [dtype, kv_share, activation, mask, tables] = GetParam();

    gdpa_fwd_problem p;
    p.mode        = mode_enum::group;
    p.nhead_q     = 3;
    p.batch       = 8 * num_cus() + 3;
    p.scale       = 1.f / 16;
    p.activation  = activation;
    p.mask        = mask_info::decode(mask);
    p.q_encodings = tables;
    p.kv_share    = kv_share;
    p.seqlen_q.clear();
    for(int b = 0; b < p.batch; ++b)
        p.seqlen_q.push_back(b % 7 == 3 ? 0 : 70 - 9 * (b % 5));
    p.seqlen_k = {100};
    if(dtype == "fp16")
        run_case<GdpaFwdFp16>(p, "_resident_");
    else
        run_case<GdpaFwdBf16>(p, "_resident_");
}

INSTANTIATE_TEST_SUITE_P(Maps,
                         GdpaFwdSharedKeys,
                         testing::Values(SharedKeysParam{"bf16", 16, "fast_gelu", "0", 0},
                                         SharedKeysParam{"bf16", 21, "relu", "0", 0},
                                         SharedKeysParam{"bf16", -16, "fast_gelu", "0", 0},
                                         SharedKeysParam{"bf16", 16, "fast_gelu", "t", 0},
                                         SharedKeysParam{"bf16", 16, "fast_gelu", "b:20,10", 0},
                                         SharedKeysParam{
                                             "bf16", 16, "fast_gelu", "c:40,causal,self", 0},
                                         SharedKeysParam{"bf16", 32, "silu", "0", 2},
                                         SharedKeysParam{"fp16", 16, "fast_gelu", "0", 0}));

// (... with a bit mask of pairs, a batch its own: no batches at once)
TEST(GdpaFwdSharedKeysMask, Pairs)
{
    gdpa_fwd_problem p;
    p.mode              = mode_enum::group;
    p.nhead_q           = 3;
    p.batch             = 8 * num_cus() + 3;
    p.scale             = 1.f / 16;
    p.kv_share          = 16;
    p.attn_mask_density = 0.5f;
    p.seqlen_q.clear();
    for(int b = 0; b < p.batch; ++b)
        p.seqlen_q.push_back(b % 7 == 3 ? 0 : 70 - 9 * (b % 5));
    p.seqlen_k = {100};
    run_case<GdpaFwdBf16>(p, "_resident_");
}

// ... and under the fused norms, where the block's Q is the encoded one: keys staged and
// rotating, without and with the block's residual, on three heads and on six (a cluster of two
// workgroups).
// (dtype, keys, the block's residual, nhead_q)
using QEncodingPreNormParam = std::tuple<std::string, int, bool, int>;

class GdpaFwdQEncodingsPreNorm : public testing::TestWithParam<QEncodingPreNormParam>
{
};

TEST_P(GdpaFwdQEncodingsPreNorm, MatchesReference)
{
    const auto [dtype, keys, residual, nhead_q] = GetParam();

    gdpa_fwd_problem p;
    p.mode             = mode_enum::group;
    p.nhead_q          = nhead_q;
    p.batch            = 4;
    p.scale            = 1.f / 16;
    p.prenorm          = true;
    p.norm_weights     = true;
    p.prenorm_residual = residual;
    p.q_encodings      = 3;
    p.seqlen_q         = {300, 1, 129, 257};
    p.seqlen_k         = {keys, std::max(1, keys - 1), 64, std::max(1, keys - 37)};
    reach_long_batch_kernels(p, false);
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    EXPECT_EQ(dtype == "fp16" ? run_gdpa_fwd<GdpaFwdFp16>(p, config)
                              : run_gdpa_fwd<GdpaFwdBf16>(p, config),
              gdpa_fwd_result::success);
}

INSTANTIATE_TEST_SUITE_P(Norms,
                         GdpaFwdQEncodingsPreNorm,
                         testing::Combine(testing::Values("bf16", "fp16"),
                                          testing::Values(100, 300),
                                          testing::Bool(),
                                          testing::Values(3)));
INSTANTIATE_TEST_SUITE_P(Cluster,
                         GdpaFwdQEncodingsPreNorm,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Values(100, 300),
                                          testing::Values(true),
                                          testing::Values(6)));

// A bit mask of (query, key) pairs (gdpa_fwd_args::attn_mask_ptr), in the kernels' run-time
// copy: every pair on its own at several densities (none kept, all kept), whole key tiles
// kept or masked (the key tiles at a query tile's ends are skipped), records that name every key
// tile (nothing skipped), with a window and another activation, under the fused norms, and on a
// grid that takes the K/V-resident kernel.
// (dtype, group mode, density, shape, loose, activation, mask, keys, norms: 0 none / 1 the
// pre-norm block / 2 with its residual, nhead_q, grid big enough for the resident kernel)
using AttnMaskParam = std::tuple<std::string,
                                 bool,
                                 float,
                                 std::string,
                                 bool,
                                 std::string,
                                 std::string,
                                 int,
                                 int,
                                 int,
                                 bool>;

class GdpaFwdAttnMask : public testing::TestWithParam<AttnMaskParam>
{
};

TEST_P(GdpaFwdAttnMask, MatchesReference)
{
    const auto [dtype,
                group,
                density,
                shape,
                loose,
                activation,
                mask,
                keys,
                norms,
                nhead_q,
                big_grid] = GetParam();

    gdpa_fwd_problem p;
    p.mode              = group ? mode_enum::group : mode_enum::batch;
    p.nhead_q           = nhead_q;
    p.batch             = big_grid ? (2 * num_cus() + 2) / 3 : 4;
    p.scale             = 1.f / 16;
    p.activation        = activation;
    p.mask              = mask_info::decode(mask);
    p.prenorm           = norms > 0;
    p.norm_weights      = norms > 0;
    p.prenorm_residual  = norms > 1;
    p.attn_mask_density = density;
    p.attn_mask_shape   = shape;
    p.attn_mask_loose   = loose;
    if(group)
    {
        p.seqlen_q.clear();
        p.seqlen_k.clear();
        for(int b = 0; b < p.batch; ++b)
        {
            p.seqlen_q.push_back(b == 0 ? 300 : 300 - 43 * (b % 5));
            p.seqlen_k.push_back(b == 0 ? keys : std::max(1, keys - 9 * (b % 5)));
        }
    }
    else
    {
        p.seqlen_q = {300};
        p.seqlen_k = {keys};
    }
    reach_long_batch_kernels(p, big_grid);
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    EXPECT_EQ(dtype == "fp16" ? run_gdpa_fwd<GdpaFwdFp16>(p, config)
                              : run_gdpa_fwd<GdpaFwdBf16>(p, config),
              gdpa_fwd_result::success);
}

INSTANTIATE_TEST_SUITE_P(Pairs,
                         GdpaFwdAttnMask,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Values(true),
                                          testing::Values(0.f, 0.1f, 0.5f, 1.f),
                                          testing::Values("random"),
                                          testing::Values(false),
                                          testing::Values("fast_gelu"),
                                          testing::Values("0"),
                                          testing::Values(100, 900),
                                          testing::Values(0),
                                          testing::Values(3),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(KeyTiles,
                         GdpaFwdAttnMask,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Values(true),
                                          testing::Values(0.5f),
                                          testing::Values("block", "holes"),
                                          testing::Bool(),
                                          testing::Values("fast_gelu"),
                                          testing::Values("0"),
                                          testing::Values(900),
                                          testing::Values(0),
                                          testing::Values(3),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(WindowsAndActivations,
                         GdpaFwdAttnMask,
                         testing::Combine(testing::Values("bf16", "fp16"),
                                          testing::Bool(),
                                          testing::Values(0.5f),
                                          testing::Values("random"),
                                          testing::Values(false),
                                          testing::Values("relu"),
                                          testing::Values("b", "t:200,20"),
                                          testing::Values(300),
                                          testing::Values(0),
                                          testing::Values(3),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(Norms,
                         GdpaFwdAttnMask,
                         testing::Combine(testing::Values("bf16", "fp16"),
                                          testing::Values(true),
                                          testing::Values(0.5f),
                                          testing::Values("random", "block"),
                                          testing::Values(false),
                                          testing::Values("fast_gelu"),
                                          testing::Values("0"),
                                          testing::Values(100, 300),
                                          testing::Values(1, 2),
                                          testing::Values(3),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(NormsCluster,
                         GdpaFwdAttnMask,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Values(true),
                                          testing::Values(0.5f),
                                          testing::Values("random"),
                                          testing::Values(false),
                                          testing::Values("fast_gelu"),
                                          testing::Values("0"),
                                          testing::Values(300),
                                          testing::Values(2),
                                          testing::Values(2, 6),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(Resident,
                         GdpaFwdAttnMask,
                         testing::Combine(testing::Values("bf16"),
                                          testing::Bool(),
                                          testing::Values(0.5f),
                                          testing::Values("random", "block"),
                                          testing::Values(false),
                                          testing::Values("fast_gelu"),
                                          testing::Values("0"),
                                          testing::Values(256, 384),
                                          testing::Values(0),
                                          testing::Values(3),
                                          testing::Values(true)));

// The context / target mask (gdpa_fwd_args::context_len_ptr / context_len), in the kernels'
// run-time copy: queries and keys the same positions (the targets' own keys a second range of
// key tiles) and keys of the context alone, every flag, no context at all, with a window and
// a bit mask on top, under the fused norms (keys staged and rotating, a cluster), and on a
// grid that takes the K/V-resident kernel (its key tiles staged at once and a chunk at a time).
// (group mode, mask, queries, keys, bit mask density (below 0: none), norms: 0 none / 2 the
// pre-norm block with its residual, nhead_q, grid big enough for the resident kernel)
using ContextMaskParam = std::tuple<bool, std::string, int, int, float, int, int, bool>;

class GdpaFwdContextMask : public testing::TestWithParam<ContextMaskParam>
{
};

TEST_P(GdpaFwdContextMask, MatchesReference)
{
    const auto [group, mask, queries, keys, density, norms, nhead_q, big_grid] = GetParam();

    gdpa_fwd_problem p;
    p.mode              = group ? mode_enum::group : mode_enum::batch;
    p.nhead_q           = nhead_q;
    p.batch             = big_grid ? (2 * num_cus() + 2) / 3 : 4;
    p.scale             = 1.f / 16;
    p.mask              = mask_info::decode(mask);
    p.prenorm           = norms > 0;
    p.norm_weights      = norms > 0;
    p.prenorm_residual  = norms > 1;
    p.attn_mask_density = density;
    if(group)
    {
        p.seqlen_q.clear();
        p.seqlen_k.clear();
        for(int b = 0; b < p.batch; ++b)
        {
            p.seqlen_q.push_back(std::max(1, queries - 43 * (b % 5)));
            p.seqlen_k.push_back(std::max(1, keys - 43 * (b % 5)));
        }
    }
    else
    {
        p.seqlen_q = {queries};
        p.seqlen_k = {keys};
    }
    reach_long_batch_kernels(p, big_grid);
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    EXPECT_EQ(run_gdpa_fwd<GdpaFwdBf16>(p, config), gdpa_fwd_result::success);
}

INSTANTIATE_TEST_SUITE_P(
    Positions,
    GdpaFwdContextMask,
    testing::Combine(testing::Values(true),
                     testing::Values("c:300", "c:300,causal", "c:300,self", "c:333,causal,self"),
                     testing::Values(700),
                     testing::Values(700),
                     testing::Values(-1.f),
                     testing::Values(0),
                     testing::Values(3),
                     testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(ContextKeys,
                         GdpaFwdContextMask,
                         testing::Combine(testing::Bool(),
                                          testing::Values("c:300,causal,self", "c:50,causal,self"),
                                          testing::Values(500),
                                          testing::Values(100),
                                          testing::Values(-1.f),
                                          testing::Values(0),
                                          testing::Values(3),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(NoContext,
                         GdpaFwdContextMask,
                         testing::Combine(testing::Values(true),
                                          testing::Values("c:0", "c:0,self"),
                                          testing::Values(300),
                                          testing::Values(300),
                                          testing::Values(-1.f),
                                          testing::Values(0, 2),
                                          testing::Values(3),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(WithOtherMasks,
                         GdpaFwdContextMask,
                         testing::Combine(testing::Values(true),
                                          testing::Values("t:200,50+c:300,causal,self",
                                                          "c:300,causal,self"),
                                          testing::Values(700),
                                          testing::Values(700),
                                          testing::Values(0.5f),
                                          testing::Values(0),
                                          testing::Values(3),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(Norms,
                         GdpaFwdContextMask,
                         testing::Combine(testing::Values(true),
                                          testing::Values("c:150,causal,self"),
                                          testing::Values(600),
                                          testing::Values(200, 600),
                                          testing::Values(-1.f),
                                          testing::Values(2),
                                          testing::Values(3, 6),
                                          testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(Resident,
                         GdpaFwdContextMask,
                         testing::Combine(testing::Bool(),
                                          testing::Values("c:100,causal,self"),
                                          testing::Values(700),
                                          testing::Values(256, 700),
                                          testing::Values(-1.f),
                                          testing::Values(0),
                                          testing::Values(3),
                                          testing::Values(true)));

TEST(GdpaFwdEdge, EmptyBatches)
{
    for(bool big_grid : {false, true})
    {
        gdpa_fwd_problem p;
        p.mode    = mode_enum::group;
        p.nhead_q = 3;
        p.nhead_k = 3;
        p.batch   = big_grid ? (2 * num_cus() + 2) / 3 : 4;
        p.scale   = 1.f / 16;
        p.seqlen_q.assign(p.batch, 200);
        p.seqlen_k.assign(p.batch, 256);
        p.seqlen_k[1] = 0;
        p.seqlen_q[2] = 0;
        reach_long_batch_kernels(p, big_grid);
        run_case<GdpaFwdBf16>(p, big_grid ? nullptr : kSmallGridKernel);
    }
}

// ... and the pre-norm kernel's: the norms of no keys' O (0, or the Q residual)
TEST(GdpaFwdEdge, PreNormEmptyBatches)
{
    // (the keys staged, and rotating)
    for(int keys : {100, 256})
    {
        gdpa_fwd_problem p;
        p.mode    = mode_enum::group;
        p.nhead_q = 3;
        p.nhead_k = 3;
        p.batch   = 4;
        p.scale   = 1.f / 16;
        p.prenorm = true;
        p.seqlen_q.assign(p.batch, 200);
        p.seqlen_k.assign(p.batch, keys);
        p.seqlen_k[1] = 0;
        p.seqlen_q[2] = 0;
        reach_long_batch_kernels(p, false);
        gdpa_fwd_run_config config;
        config.repeat = 0;
        EXPECT_EQ(run_gdpa_fwd<GdpaFwdBf16>(p, config), gdpa_fwd_result::success) << keys;
    }
}

// gdpa_fwd's own argument checks, without the runner: -1 for heads no kernel takes, and an
// empty problem (no batches or no queries) launches nothing and succeeds.
class GdpaFwdApi : public testing::Test
{
    protected:
    void SetUp() override
    {
        args.q_ptr = args.k_ptr = args.v_ptr = buf.GetDeviceBuffer();
        args.o_ptr                           = buf.GetDeviceBuffer();
        args.seqstart_q_ptr = args.seqstart_k_ptr = seqstart.GetDeviceBuffer();
        seqstart.SetZero();
        args.seqlen_q = args.seqlen_k = 0;
        args.batch                    = 1;
        args.max_seqlen_q             = 1;
        args.max_seqlen_k             = 1;
        args.hdim_q = args.hdim_v = 128;
        args.nhead_q = args.nhead_k = 1;
        args.scale_s                = 1.f;
        args.stride_q = args.stride_k = args.stride_v = args.stride_o = 128;
        args.nhead_stride_q = args.nhead_stride_k = args.nhead_stride_v = args.nhead_stride_o = 128;
    }
    ck_tile::DeviceMem buf{4096};
    ck_tile::DeviceMem seqstart{2 * sizeof(int32_t)};
    gdpa_fwd_traits traits{
        128, 128, "bf16", true, ck_tile::BlockAttentionActivationEnum::FAST_GELU};
    gdpa_fwd_args args{};
};

TEST_F(GdpaFwdApi, RejectsInvalidHeads)
{
    for(auto [h, h_k] : {std::pair{1, 0}, std::pair{4, 3}, std::pair{0, 1}, std::pair{-2, 1}})
    {
        args.nhead_q = h;
        args.nhead_k = h_k;
        EXPECT_LT(gdpa_fwd(traits, args, ck_tile::stream_config{}), 0) << h << "/" << h_k;
    }
}

TEST_F(GdpaFwdApi, RejectsNegativeLengths)
{
    args.max_seqlen_q = -1;
    EXPECT_LT(gdpa_fwd(traits, args, ck_tile::stream_config{}), 0);
    args.max_seqlen_q = 1;
    args.max_seqlen_k = -1;
    EXPECT_LT(gdpa_fwd(traits, args, ck_tile::stream_config{}), 0);
    args.max_seqlen_k = 1;
    args.batch        = -1;
    EXPECT_LT(gdpa_fwd(traits, args, ck_tile::stream_config{}), 0);
}

TEST_F(GdpaFwdApi, EmptyProblemLaunchesNothing)
{
    for(bool group : {true, false})
    {
        traits.is_group_mode = group;
        for(auto [batch, max_seqlen_q] : {std::pair{0, 1}, std::pair{1, 0}})
        {
            args.batch        = batch;
            args.max_seqlen_q = max_seqlen_q;
            (void)hipGetLastError();
            EXPECT_GE(gdpa_fwd(traits, args, ck_tile::stream_config{}), 0)
                << group << " " << batch << " " << max_seqlen_q;
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_EQ(hipGetLastError(), hipSuccess);
        }
    }
}

TEST(GdpaFwdEdge, UnsupportedHeadDim)
{
    gdpa_fwd_problem p;
    p.hdim = 64;
    gdpa_fwd_run_config c;
    c.repeat = 0;
    EXPECT_EQ(run_gdpa_fwd<GdpaFwdBf16>(p, c), gdpa_fwd_result::no_instance);
}

} // namespace
