// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// gdpa_fwd against the CPU reference on gfx1250: both kernels (the K/V-resident one on a grid
// that fills the CUs twice over with at most 384 keys, the q-loop otherwise), batch and group
// mode, MHA and GQA, key lengths around a key tile and the resident limit; and the mega kernel
// (the RMS norm over a row's three heads, with the Q residual and the layer norm of Q) around
// the keys a team keeps staged.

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
    EXPECT_NE(kname.find(resident ? "_resident_" : "_qloop_"), std::string::npos) << kname;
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

// (dtype, group mode, Q residual, layer norm, nhead_k, keys, queries, the norms' arguments: 0,
// or weights, a bias, another eps and a residual, 1: a tensor of its own, 2: Q, 3: none)
using MegaParam = std::tuple<std::string, bool, bool, bool, int, int, int, int>;

class GdpaFwdMega : public testing::TestWithParam<MegaParam>
{
};

TEST_P(GdpaFwdMega, MatchesReference)
{
    const auto [dtype, group, q_residual, layernorm, nhead_k, keys, queries, norm_args] =
        GetParam();

    gdpa_fwd_problem p;
    p.norm_weights  = norm_args != 0;
    p.norm_residual = norm_args == 3 ? 0 : norm_args;
    p.norm_eps      = norm_args != 0 ? 1e-3f : 1e-5f;
    p.mode          = group ? mode_enum::group : mode_enum::batch;
    p.nhead_q       = 3; // a head a team
    p.nhead_k       = nhead_k;
    p.batch         = 5;
    p.scale         = 1.f / 16;
    p.rms_norm      = true;
    p.q_residual    = q_residual;
    p.layernorm     = layernorm;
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
    ASSERT_EQ(result, gdpa_fwd_result::success);
    // (the instance with the arguments' code where they are given; up to 128 keys a batch
    // staged, more streaming; a residual that is Q, or arguments without a residual on
    // streaming keys: the instance that keeps Q in LDS)
    const std::string path = std::string("_mega") + (q_residual ? "_qres" : "") +
                             (layernorm ? "_ln" : "") + (norm_args != 0 ? "_affine" : "") +
                             (norm_args == 2 || (norm_args == 3 && keys > 128) ? "_stream_resq"
                              : keys > 128                                     ? "_stream"
                                                                               : "") +
                             (group ? "_pssk_" : "_npad_");
    EXPECT_NE(kname.find(path), std::string::npos) << kname;
}

std::string mega_param_name(const testing::TestParamInfo<MegaParam>& info)
{
    const auto [dtype, group, q_residual, layernorm, nhead_k, keys, queries, norm_args] =
        info.param;
    std::ostringstream s;
    s << dtype << (group ? "_group" : "_batch") << (q_residual ? "_qres" : "")
      << (layernorm ? "_ln" : "") << "_hk" << nhead_k << "_k" << keys << "_q" << queries
      << (norm_args == 3   ? "_args_nores"
          : norm_args == 2 ? "_args_resq"
          : norm_args == 1 ? "_args"
                           : "");
    return s.str();
}

// The cases of up to a few query tiles are cheap and take every combination; those of more
// than a workgroup's 4096 rows (5252 queries: their CPU reference is most of the test's time)
// take the combinations of the norms on a few key counts.
const auto kMegaDtypes = testing::Values("fp16", "bf16");

// up to 128 keys a batch (staged once) and more (streaming); one query tile, a partial one,
// several
INSTANTIATE_TEST_SUITE_P(Norms,
                         GdpaFwdMega,
                         testing::Combine(kMegaDtypes,
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(3, 1),
                                          testing::Values(1, 33, 128, 129, 256, 500),
                                          testing::Values(1, 128, 300),
                                          testing::Values(0)),
                         mega_param_name);
INSTANTIATE_TEST_SUITE_P(NormsLongQueries,
                         GdpaFwdMega,
                         testing::Combine(kMegaDtypes,
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(128, 500),
                                          testing::Values(5252),
                                          testing::Values(0)),
                         mega_param_name);

// ... with weights, a bias and another eps, and a residual past the RMS norm (1) or none (3)
INSTANTIATE_TEST_SUITE_P(NormArguments,
                         GdpaFwdMega,
                         testing::Combine(kMegaDtypes,
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(128, 500),
                                          testing::Values(300),
                                          testing::Values(1, 3)),
                         mega_param_name);
INSTANTIATE_TEST_SUITE_P(NormArgumentsLongQueries,
                         GdpaFwdMega,
                         testing::Combine(kMegaDtypes,
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(500),
                                          testing::Values(5252),
                                          testing::Values(1, 3)),
                         mega_param_name);

// ... the residual Q itself: a tile's Q kept in LDS for it (one tile, a partial one, several;
// keys within a key tile and many)
INSTANTIATE_TEST_SUITE_P(QResidualKept,
                         GdpaFwdMega,
                         testing::Combine(kMegaDtypes,
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(1, 33, 128, 129, 500),
                                          testing::Values(1, 128, 300),
                                          testing::Values(2)),
                         mega_param_name);
INSTANTIATE_TEST_SUITE_P(QResidualKeptSharedKeys,
                         GdpaFwdMega,
                         testing::Combine(kMegaDtypes,
                                          testing::Bool(),
                                          testing::Values(true),
                                          testing::Values(true),
                                          testing::Values(1),
                                          testing::Values(1, 129),
                                          testing::Values(1, 300),
                                          testing::Values(2)),
                         mega_param_name);
INSTANTIATE_TEST_SUITE_P(QResidualKeptLongQueries,
                         GdpaFwdMega,
                         testing::Combine(kMegaDtypes,
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Bool(),
                                          testing::Values(3),
                                          testing::Values(500),
                                          testing::Values(5252),
                                          testing::Values(2)),
                         mega_param_name);

const std::vector<std::tuple<int, int>> kHeads{{3, 3}, {4, 1}};

// the q-loop on a small grid; with 5252 queries (several query tiles a workgroup) on a few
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

// a grid that fills the CUs twice over: resident up to 384 keys, the q-loop past them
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

// ... and the mega kernel's: the norms of no keys' O (0, or the Q residual)
TEST(GdpaFwdEdge, MegaEmptyBatches)
{
    for(int norms = 0; norms < 4; ++norms)
    {
        gdpa_fwd_problem p;
        p.mode       = mode_enum::group;
        p.nhead_q    = 3;
        p.nhead_k    = 3;
        p.batch      = 4;
        p.scale      = 1.f / 16;
        p.rms_norm   = true;
        p.q_residual = norms & 1;
        p.layernorm  = norms & 2;
        p.seqlen_q.assign(p.batch, 200);
        p.seqlen_k.assign(p.batch, 256);
        p.seqlen_k[1] = 0;
        p.seqlen_q[2] = 0;
        gdpa_fwd_run_config config;
        config.repeat = 0;
        EXPECT_EQ(run_gdpa_fwd<GdpaFwdBf16>(p, config), gdpa_fwd_result::success) << norms;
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
