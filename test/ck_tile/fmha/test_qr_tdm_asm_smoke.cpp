// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck_tile/host/device_memory.hpp"
#include "fmha_reference.hpp"
#include "fmha_test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using Data          = ck_tile::bf16_t;
namespace reference = ck_tile::test::reference;

template <int N, int Occupancy, bool Masked>
struct AsmSmokeKernel
{
    using Shape  = ck_tile::TileFmhaShape<ck_tile::sequence<128, N, 32, 128, 32, 128>,
                                          ck_tile::sequence<4, 1, 1>,
                                          ck_tile::sequence<16, 16, 32>,
                                          ck_tile::sequence<4, 1, 1>,
                                          ck_tile::sequence<16, 16, 32>,
                                          true>;
    using Traits = ck_tile::TileFmhaTraits<true,
                                           true,
                                           true,
                                           true,
                                           false,
                                           ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                           false,
                                           false,
                                           false,
                                           ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                                           Occupancy,
                                           false,
                                           false>;
    using Problem =
        ck_tile::BlockFmhaPipelineProblem<Data,
                                          Data,
                                          Data,
                                          float,
                                          float,
                                          Data,
                                          std::uint8_t,
                                          float,
                                          Data,
                                          float,
                                          Data,
                                          Shape,
                                          false,
                                          ck_tile::ComposedAttention<0, CK_TILE_FMHA_FWD_FAST_EXP2>,
                                          ck_tile::SimplifiedGenericAttentionMask<Masked>,
                                          false,
                                          Traits>;
    using Policy   = ck_tile::FmhaTdmAsmPolicyFor<Problem, 1>;
    using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmAsm<Problem, Policy>;
    using Epilogue =
        ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;
    using type = ck_tile::FmhaFwdKernel<Pipeline, Epilogue>;
};

template <int N, int Occupancy, bool Masked>
void RunAsmSmoke(int seqlen_q, int seqlen_k)
{
    if(ck_tile::get_device_name().compare(0, 7, "gfx1250") != 0)
        GTEST_SKIP() << "qr_tdm_asm smoke test requires gfx1250";

    using Kernel          = typename AsmSmokeKernel<N, Occupancy, Masked>::type;
    constexpr int kBatch  = 1;
    constexpr int kHeadsQ = 2;
    constexpr int kHeadsK = 1;
    constexpr int kDim    = 128;

    auto make_input = [&](int heads, int seqlen, int phase) {
        std::vector<Data> data(std::size_t(kBatch) * heads * seqlen * kDim);
        for(int h = 0; h < heads; ++h)
            for(int s = 0; s < seqlen; ++s)
                for(int d = 0; d < kDim; ++d)
                {
                    const float x =
                        0.31f * std::sin((s + 1) * (0.059f + phase * 0.017f) + (d + 1) * 0.131f +
                                         h * 0.47f) +
                        0.11f * std::cos((s + 1) * (d % 7 + 1) * 0.029f + phase * 0.37f);
                    data[(std::size_t(h) * seqlen + s) * kDim + d] = ck_tile::type_convert<Data>(x);
                }
        return data;
    };

    const auto q    = make_input(kHeadsQ, seqlen_q, 0);
    const auto k    = make_input(kHeadsK, seqlen_k, 1);
    const auto v    = make_input(kHeadsK, seqlen_k, 2);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Data> o(q.size(), ck_tile::type_convert<Data>(nan));

    ck_tile::DeviceMem q_dev(q.size() * sizeof(Data));
    ck_tile::DeviceMem k_dev(k.size() * sizeof(Data));
    ck_tile::DeviceMem v_dev(v.size() * sizeof(Data));
    ck_tile::DeviceMem o_dev(o.size() * sizeof(Data));
    q_dev.ToDevice(q.data());
    k_dev.ToDevice(k.data());
    v_dev.ToDevice(v.data());
    o_dev.ToDevice(o.data());

    fmha_fwd_args args{};
    args.q_ptr             = q_dev.GetDeviceBuffer();
    args.k_ptr             = k_dev.GetDeviceBuffer();
    args.v_ptr             = v_dev.GetDeviceBuffer();
    args.o_ptr             = o_dev.GetDeviceBuffer();
    args.batch             = kBatch;
    args.nhead_q           = kHeadsQ;
    args.nhead_k           = kHeadsK;
    args.hdim_q            = kDim;
    args.hdim_v            = kDim;
    args.seqlen_q          = seqlen_q;
    args.seqlen_k          = seqlen_k;
    args.max_seqlen_q      = seqlen_q;
    args.stride_q          = kDim;
    args.stride_k          = kDim;
    args.stride_v          = kDim;
    args.stride_o          = kDim;
    args.nhead_stride_q    = seqlen_q * kDim;
    args.nhead_stride_k    = seqlen_k * kDim;
    args.nhead_stride_v    = seqlen_k * kDim;
    args.nhead_stride_o    = seqlen_q * kDim;
    args.batch_stride_q    = kHeadsQ * seqlen_q * kDim;
    args.batch_stride_k    = kHeadsK * seqlen_k * kDim;
    args.batch_stride_v    = kHeadsK * seqlen_k * kDim;
    args.batch_stride_o    = kHeadsQ * seqlen_q * kDim;
    args.scale_s           = 1.0f / std::sqrt(static_cast<float>(kDim));
    args.window_size_left  = -1;
    args.window_size_right = Masked ? 0 : -1;
    args.mask_type = static_cast<int>(Masked ? mask_enum::mask_top_left : mask_enum::no_mask);

    const auto [kargs, grid] = fmha_fwd_create_kargs_and_grids<Kernel>(args);
    ASSERT_TRUE(Kernel::IsSupportedArgument(kargs));
    ck_tile::launch_kernel(ck_tile::stream_config{nullptr, false, 0, 0, 1},
                           ck_tile::make_kernel<Kernel::kBlockPerCu, ck_tile::gfx125_t>(
                               Kernel{}, grid, Kernel::BlockSize(), 0, kargs));
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    o_dev.FromDevice(o.data());
    auto decode = [](const std::vector<Data>& in) {
        std::vector<float> out(in.size());
        std::transform(in.begin(), in.end(), out.begin(), [](Data x) {
            return ck_tile::type_convert<float>(x);
        });
        return out;
    };
    const auto qf = decode(q), kf = decode(k), vf = decode(v), of = decode(o);

    reference::Sequence seq;
    seq.q               = {qf.data(), qf.size(), 0, std::size_t(seqlen_q) * kDim, kDim, 1};
    seq.k               = {kf.data(), kf.size(), 0, std::size_t(seqlen_k) * kDim, kDim, 1};
    seq.v               = {vf.data(), vf.size(), 0, std::size_t(seqlen_k) * kDim, kDim, 1};
    seq.query_length    = seqlen_q;
    seq.key_length      = seqlen_k;
    seq.query_heads     = kHeadsQ;
    seq.kv_heads        = kHeadsK;
    seq.query_dimension = kDim;
    seq.value_dimension = kDim;
    seq.score_scale     = args.scale_s;
    seq.is_masked       = [](std::size_t row, std::size_t key) { return Masked && (key > row); };

    const std::vector<reference::Sequence> seqs{seq};
    const reference::Output actual{{of.data(), of.size(), 0, std::size_t(seqlen_q) * kDim, kDim, 1},
                                   std::nullopt};
    const auto expected = reference::Compute(seqs);
    const reference::AccuracyContract contract{7, static_cast<std::size_t>(N)};
    const auto metrics = reference::Compare(seqs, expected, {actual}, {}, contract);
    EXPECT_TRUE(metrics.passed) << "maxabs=" << metrics.max_abs_error
                                << " max_component_ratio=" << metrics.max_component_ratio;
    EXPECT_EQ(metrics.checked_rows, std::size_t(kHeadsQ) * seqlen_q);
    EXPECT_EQ(metrics.checked_elements, o.size());
}

class QrTdmAsmSmoke : public ck_tile::test::Gfx125FmhaTest
{
};

#if !defined(CK_TILE_TEST_QR_TDM_ASM_SMOKE_N) || CK_TILE_TEST_QR_TDM_ASM_SMOKE_N == 128
TEST_F(QrTdmAsmSmoke, Bf16M128N128Dense) { RunAsmSmoke<128, 2, false>(128, 300); }
#endif

#if !defined(CK_TILE_TEST_QR_TDM_ASM_SMOKE_N) || CK_TILE_TEST_QR_TDM_ASM_SMOKE_N == 256
TEST_F(QrTdmAsmSmoke, Bf16M128N256Causal) { RunAsmSmoke<256, 1, true>(256, 515); }
#endif

} // namespace
