// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// gdpa_fwd against the CPU reference on gfx1250: both kernels (the K/V-resident one on a grid
// that fills the CUs twice over with at most 384 keys, the stream kernel otherwise), batch and
// group mode, MHA and GQA, key lengths around a key tile and the resident limit; and the pre-norm
// kernel (the RMS norm over a row's three heads, with the Q residual and the layer norm of Q)
// around the keys a team keeps staged.

#include "gdpa_fwd_runner.hpp"

#include <hip/hip_runtime.h>

#include <gtest/gtest.h>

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

// the kernel the dispatcher should take: GFX125_GDPA_RESIDENT in codegen/ops/gdpa_fwd.py
bool expect_resident(int batch, int nhead_q, int max_seqlen_q, int max_seqlen_k)
{
    return max_seqlen_k > 0 && max_seqlen_k <= 384 &&
           1LL * batch * nhead_q * ((max_seqlen_q + 12287) / 12288) >= 2LL * num_cus();
}

template <typename DataTypeConfig>
void run_case(gdpa_fwd_problem problem, int max_seqlen_q, int max_seqlen_k)
{
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    std::string kname;
    config.selected_kernel       = &kname;
    const gdpa_fwd_result result = run_gdpa_fwd<DataTypeConfig>(problem, config);
    ASSERT_EQ(result, gdpa_fwd_result::success);
    const bool resident =
        expect_resident(problem.batch, problem.nhead_q, max_seqlen_q, max_seqlen_k);
    EXPECT_NE(kname.find(resident ? "_resident_" : "_stream_"), std::string::npos) << kname;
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
    if(dtype == "fp16")
        run_case<GdpaFwdFp16>(p, queries, keys);
    else
        run_case<GdpaFwdBf16>(p, queries, keys);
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
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    std::string kname;
    config.selected_kernel       = &kname;
    const gdpa_fwd_result result = dtype == "fp16" ? run_gdpa_fwd<GdpaFwdFp16>(p, config)
                                                   : run_gdpa_fwd<GdpaFwdBf16>(p, config);
    // Two instances: the keys staged (up to 128, without the residual), and Q kept in LDS
    // (the rest).
    const bool kept = norm_args == 2 || keys > 128;
    ASSERT_EQ(result, gdpa_fwd_result::success);
    const std::string path =
        std::string("_prenorm") + (kept ? "_qkept" : "") + (group ? "_pssk_" : "_npad_");
    EXPECT_NE(kname.find(path), std::string::npos) << kname;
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

// The cases of up to a few query tiles are cheap and take every combination; those of more
// than a workgroup's 4096 rows (5252 queries: their CPU reference is most of the test's time)
// take the combinations of the norms on a few key counts.
const auto kPreNormDtypes = testing::Values("fp16", "bf16");

// up to 128 keys a batch (staged once) and more (streaming); one query tile, a partial one,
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

// the stream kernel on a small grid; with 5252 queries (several query tiles a workgroup) on a few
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

// a grid that fills the CUs twice over: resident up to 384 keys, the stream kernel past them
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
    gdpa_fwd_run_config config;
    config.repeat = 0; // no timing
    EXPECT_EQ(dtype == "fp16" ? run_gdpa_fwd<GdpaFwdFp16>(p, config)
                              : run_gdpa_fwd<GdpaFwdBf16>(p, config),
              gdpa_fwd_result::success);
}

// every activation, on the keys' resident and streaming paths, without and with the norms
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

// The Q encoding tables, added to Q in the kernels' run-time copy: where the keys stream and
// where they stay resident (a grid that fills the CUs twice over; 384 keys are staged a part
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
    if(dtype == "fp16")
        run_case<GdpaFwdFp16>(p, 300, keys);
    else
        run_case<GdpaFwdBf16>(p, 300, keys);
}

INSTANTIATE_TEST_SUITE_P(Stream,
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
// and those in a row on the same keys at once. Every 16 or 5 batches on a key batch, a map
// with no two batches in a row on one (-16), a mask (a batch its own windows: no batches at
// once), another activation, a Q encoding table.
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
        run_case<GdpaFwdFp16>(p, 70, 100);
    else
        run_case<GdpaFwdBf16>(p, 70, 100);
}

INSTANTIATE_TEST_SUITE_P(Maps,
                         GdpaFwdSharedKeys,
                         testing::Values(SharedKeysParam{"bf16", 16, "fast_gelu", "0", 0},
                                         SharedKeysParam{"bf16", 5, "relu", "0", 0},
                                         SharedKeysParam{"bf16", -16, "fast_gelu", "0", 0},
                                         SharedKeysParam{"bf16", 16, "fast_gelu", "t", 0},
                                         SharedKeysParam{"bf16", 4, "silu", "0", 2},
                                         SharedKeysParam{"fp16", 16, "fast_gelu", "0", 0}));

// ... and under the fused norms, where the block's Q is the encoded one: keys staged and
// streaming, without and with the block's residual, on three heads and on six (a cluster of two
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
        run_case<GdpaFwdBf16>(p, 200, 256);
    }
}

// ... and the pre-norm kernel's: the norms of no keys' O (0, or the Q residual)
TEST(GdpaFwdEdge, PreNormEmptyBatches)
{
    // (the keys staged, and streaming)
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
