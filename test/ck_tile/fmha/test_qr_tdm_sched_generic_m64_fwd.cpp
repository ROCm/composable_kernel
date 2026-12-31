// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck_tile/host/device_memory.hpp"
#include "fmha_reference.hpp"
#include "fmha_test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#ifndef DataTypeConfig
#define DataTypeConfig FmhaFwdFp16
#endif

namespace {

using Data = typename FmhaFwdTypeConfig<DataTypeConfig>::QDataType;
static_assert(std::is_same_v<DataTypeConfig, FmhaFwdFp16> ||
              std::is_same_v<DataTypeConfig, FmhaFwdBf16>);
constexpr const char* kDataType = std::is_same_v<DataTypeConfig, FmhaFwdFp16> ? "fp16" : "bf16";
constexpr int kSpareRows        = 64;
namespace reference             = ck_tile::test::reference;

// Group-mode problems whose M128 grid underfills the CUs, so the generated dispatcher selects
// the M64 tile, the only tile in this instance set. Q, K, V and O are packed BSHD.
struct M64Case
{
    const char* name;
    int dimension, expected_n, query_heads, kv_heads;
    std::vector<int32_t> q_lengths, k_lengths;
    mask_enum mask;
    int window_size_left, window_size_right;
};

const std::vector<M64Case> kCases = {
    // D64 M64 also inherits the D64 N128 causal contract (max_seqlen_q >= 4096).
    {"D64Causal", 64, 128, 1, 1, {4096, 2500}, {4096, 2500}, mask_enum::mask_top_left, -1, 0},
    {"D64M64N256Causal", 64, 256, 1, 1, {4096}, {12288}, mask_enum::mask_top_left, -1, 0},
    // K longer than Q moves the causal diagonal; GQA 4:2; 1000 rows end mid M64 tile.
    {"D128CausalBottomRight",
     128,
     128,
     4,
     2,
     {1000, 777},
     {1500, 777},
     mask_enum::mask_bottom_right,
     -1,
     0},
    {"D128M64N256Causal",
     128,
     256,
     2,
     1,
     {512, 384},
     {4608, 4096},
     mask_enum::mask_bottom_right,
     -1,
     0},
    // window_generic is the mask type that selects the GenericMask (mg) kernels. It aligns the
    // window to the bottom right, the same as the top left here because Q and K lengths match.
    // (a window wide enough for the dispatch to give it to qr_tdm_sched)
    {"D128Window", 128, 128, 4, 2, {1000, 777}, {1000, 777}, mask_enum::window_generic, 300, 7},
    {"D192M64N64Causal",
     192,
     64,
     2,
     2,
     {600, 450},
     {1200, 900},
     mask_enum::mask_bottom_right,
     -1,
     0},
    {"D192M64N128Causal",
     192,
     128,
     2,
     2,
     {512, 384},
     {4608, 4096},
     mask_enum::mask_bottom_right,
     -1,
     0},
};

std::string ExpectedKernel(const M64Case& c, bool lse)
{
    const bool d64  = c.dimension == 64;
    const int dim_v = c.dimension == 192 ? 128 : c.dimension;
    const int occ   = d64 ? (c.expected_n == 256 ? 2 : 3) : (c.expected_n == 64 ? 2 : 1);
    return std::string("fmha_fwd_d") + std::to_string(c.dimension) + "_" + kDataType +
           "_group_b64x" + std::to_string(c.expected_n) + "x32x" + std::to_string(dim_v) + "x32x" +
           std::to_string(c.dimension) + "_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o" +
           std::to_string(occ) + "_qr_tdm_sched_vr" + (d64 ? "_pssk" : "_psskddv") +
           "_nlogits_nbias" + (c.mask == mask_enum::window_generic ? "_mg_" : "_mc_") +
           (lse ? "lse" : "nlse") + "_ndropout_nskip_nqscale_ntrload_nsink";
}

std::vector<Data> MakeInput(int rows, int heads, int dimension, int phase)
{
    std::vector<Data> data(std::size_t(rows) * heads * dimension);
    for(int row = 0; row < rows; ++row)
        for(int head = 0; head < heads; ++head)
            for(int dim = 0; dim < dimension; ++dim)
            {
                const float value = 0.35f * std::sin((row + 1) * (0.061f + phase * 0.017f) +
                                                     (dim + 1) * 0.137f + head * 0.71f) +
                                    0.11f * std::cos((row + 1) * (dim % 7 + 1) * 0.031f +
                                                     phase * 0.4f + head * 0.29f);
                data[(std::size_t(row) * heads + head) * dimension + dim] =
                    ck_tile::type_convert<Data>(value);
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

class QrTdmSchedGenericM64Forward
    : public ck_tile::test::Gfx125FmhaTest,
      public ::testing::WithParamInterface<std::tuple<std::size_t, bool>>
{
};

TEST_P(QrTdmSchedGenericM64Forward, GeneratedM64SampledReference)
{
    const auto& c  = kCases[std::get<0>(GetParam())];
    const bool lse = std::get<1>(GetParam());
    int device     = 0;
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
    ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);

    const int batch        = static_cast<int>(c.q_lengths.size());
    const int max_seqlen_q = *std::max_element(c.q_lengths.begin(), c.q_lengths.end());
    // Exercise the generated small-grid M64 rule (M128 blocks < CUs), not a forced launch.
    const long long m128_blocks =
        static_cast<long long>(batch) * c.query_heads * ((max_seqlen_q + 127) / 128);
    ASSERT_LT(m128_blocks, properties.multiProcessorCount);

    std::vector<int32_t> q_starts(batch + 1, 0), k_starts(batch + 1, 0);
    std::partial_sum(c.q_lengths.begin(), c.q_lengths.end(), q_starts.begin() + 1);
    std::partial_sum(c.k_lengths.begin(), c.k_lengths.end(), k_starts.begin() + 1);
    const int total_q       = q_starts.back();
    const int total_k       = k_starts.back();
    const int value_dim     = c.dimension == 192 ? 128 : c.dimension;
    const std::size_t q_row = std::size_t(c.query_heads) * c.dimension;
    const std::size_t k_row = std::size_t(c.kv_heads) * c.dimension;
    const std::size_t v_row = std::size_t(c.kv_heads) * value_dim;
    const std::size_t o_row = std::size_t(c.query_heads) * value_dim;

    const auto q    = MakeInput(total_q, c.query_heads, c.dimension, 0);
    const auto k    = MakeInput(total_k, c.kv_heads, c.dimension, 1);
    const auto v    = MakeInput(total_k, c.kv_heads, value_dim, 2);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // Spare O rows past the last sequence catch stores beyond its end.
    std::vector<Data> output((std::size_t(total_q) + kSpareRows) * o_row,
                             ck_tile::type_convert<Data>(nan));
    std::vector<float> lse_data(std::size_t(c.query_heads) * total_q, nan);
    ck_tile::DeviceMem q_device(q.size() * sizeof(Data)), k_device(k.size() * sizeof(Data)),
        v_device(v.size() * sizeof(Data)), o_device(output.size() * sizeof(Data)),
        lse_device(lse_data.size() * sizeof(float)),
        q_starts_device(q_starts.size() * sizeof(int32_t)),
        k_starts_device(k_starts.size() * sizeof(int32_t));
    q_device.ToDevice(q.data());
    k_device.ToDevice(k.data());
    v_device.ToDevice(v.data());
    o_device.ToDevice(output.data());
    lse_device.ToDevice(lse_data.data());
    q_starts_device.ToDevice(q_starts.data());
    k_starts_device.ToDevice(k_starts.data());

    std::string selected_kernel;
    fmha_fwd_args args{};
    args.selected_kernel_name = &selected_kernel;
    args.q_ptr                = q_device.GetDeviceBuffer();
    args.k_ptr                = k_device.GetDeviceBuffer();
    args.v_ptr                = v_device.GetDeviceBuffer();
    args.o_ptr                = o_device.GetDeviceBuffer();
    args.lse_ptr              = lse ? lse_device.GetDeviceBuffer() : nullptr;
    args.seqstart_q_ptr       = q_starts_device.GetDeviceBuffer();
    args.seqstart_k_ptr       = k_starts_device.GetDeviceBuffer();
    args.batch                = batch;
    args.nhead_q              = c.query_heads;
    args.nhead_k              = c.kv_heads;
    args.hdim_q               = c.dimension;
    args.hdim_v               = value_dim;
    args.seqlen_q             = total_q;
    args.seqlen_k             = total_k;
    args.max_seqlen_q         = max_seqlen_q;
    args.stride_q             = static_cast<ck_tile::index_t>(q_row);
    args.stride_o             = static_cast<ck_tile::index_t>(o_row);
    args.stride_k             = static_cast<ck_tile::index_t>(k_row);
    args.stride_v             = static_cast<ck_tile::index_t>(v_row);
    args.nhead_stride_q = args.nhead_stride_k = c.dimension;
    args.nhead_stride_v = args.nhead_stride_o = value_dim;
    args.batch_stride_q                       = static_cast<ck_tile::index_t>(q.size());
    args.batch_stride_o    = static_cast<ck_tile::index_t>(std::size_t(total_q) * o_row);
    args.batch_stride_k    = static_cast<ck_tile::index_t>(k.size());
    args.batch_stride_v    = static_cast<ck_tile::index_t>(v.size());
    args.nhead_stride_lse  = total_q;
    args.batch_stride_lse  = static_cast<ck_tile::index_t>(lse_data.size());
    args.scale_s           = 1.0f / std::sqrt(float(c.dimension));
    args.mask_type         = static_cast<int>(c.mask);
    args.window_size_left  = c.window_size_left;
    args.window_size_right = c.window_size_right;
    fmha_fwd_traits traits{};
    traits.hdim_q        = c.dimension;
    traits.hdim_v        = value_dim;
    traits.data_type     = kDataType;
    traits.is_group_mode = true;
    traits.is_v_rowmajor = true;
    traits.mask_type     = c.mask;
    traits.bias_type     = bias_enum::no_bias;
    traits.has_lse       = lse;
    traits.qscale_type   = quant_scale_enum::no_scale;

    const float result = fmha_fwd(traits, args, {nullptr, false, 0, 0, 1});
    ASSERT_GE(result, 0) << "Generated generic M64 dispatcher has no supported instance";
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_EQ(selected_kernel, ExpectedKernel(c, lse));
    o_device.FromDevice(output.data());
    if(lse)
        lse_device.FromDevice(lse_data.data());

    const auto qf = Decode(q), kf = Decode(k), vf = Decode(v), of = Decode(output);
    std::vector<reference::Sequence> sequences;
    std::vector<reference::Output> outputs;
    std::size_t logical_rows = 0;
    for(int s = 0; s < batch; ++s)
    {
        const std::size_t q_offset  = std::size_t(q_starts[s]) * q_row;
        const std::size_t k_offset  = std::size_t(k_starts[s]) * k_row;
        const std::size_t v_offset  = std::size_t(k_starts[s]) * v_row;
        const std::size_t o_offset  = std::size_t(q_starts[s]) * o_row;
        const std::size_t dimension = c.dimension;
        reference::Sequence input;
        input.q               = {qf.data(), qf.size(), q_offset, dimension, q_row, 1};
        input.k               = {kf.data(), kf.size(), k_offset, dimension, k_row, 1};
        input.v               = {vf.data(), vf.size(), v_offset, std::size_t(value_dim), v_row, 1};
        input.query_length    = c.q_lengths[s];
        input.key_length      = c.k_lengths[s];
        input.query_heads     = c.query_heads;
        input.kv_heads        = c.kv_heads;
        input.query_dimension = dimension;
        input.value_dimension = value_dim;
        input.score_scale     = args.scale_s;
        if(c.k_lengths[s] > 4096)
            input.sampled_query_rows = {
                0, 15, 16, 31, 32, 47, 48, 63, 64, 96, 127, 255, std::size_t(c.q_lengths[s] - 1)};
        // Signed intervals, independent of CK's mask implementation; every mask type here
        // except mask_top_left aligns the diagonal to the bottom right.
        const int64_t alignment =
            c.mask == mask_enum::mask_top_left ? 0 : int64_t(c.k_lengths[s]) - c.q_lengths[s];
        input.is_masked = [alignment, left = c.window_size_left, right = c.window_size_right](
                              std::size_t query, std::size_t key) {
            const auto center = static_cast<int64_t>(query) + alignment;
            const auto column = static_cast<int64_t>(key);
            return (left >= 0 && column < center - left) || (right >= 0 && column > center + right);
        };
        logical_rows += (input.sampled_query_rows.empty() ? std::size_t(c.q_lengths[s])
                                                          : input.sampled_query_rows.size()) *
                        c.query_heads;
        sequences.push_back(std::move(input));
        reference::Output actual{{of.data(), of.size(), o_offset, std::size_t(value_dim), o_row, 1},
                                 std::nullopt};
        if(lse)
            actual.lse = reference::FloatView{lse_data.data(),
                                              lse_data.size(),
                                              std::size_t(q_starts[s]),
                                              std::size_t(total_q),
                                              1,
                                              1};
        outputs.push_back(actual);
    }
    const auto expected = reference::Compute(sequences);
    const reference::AccuracyContract contract{std::is_same_v<Data, ck_tile::half_t> ? 10 : 7,
                                               static_cast<std::size_t>(c.expected_n)};
    const auto metrics        = reference::Compare(sequences, expected, outputs, {}, contract);
    std::size_t written_spare = 0;
    for(std::size_t i = std::size_t(total_q) * o_row; i < of.size(); ++i)
        written_spare += !std::isnan(of[i]);
    EXPECT_TRUE(metrics.passed) << "maxabs=" << metrics.max_abs_error
                                << " max_component_ratio=" << metrics.max_component_ratio
                                << " lse_maxabs=" << metrics.max_lse_abs_error;
    EXPECT_EQ(metrics.checked_rows, logical_rows);
    EXPECT_EQ(metrics.checked_elements, logical_rows * value_dim);
    EXPECT_EQ(metrics.checked_lse_rows, lse ? logical_rows : 0);
    EXPECT_EQ(written_spare, 0u) << "O stores past the last sequence";
    std::cout << "generic_m64_dispatch case=" << c.name << " dtype=" << kDataType << " lse=" << lse
              << " m128_blocks=" << m128_blocks << " cus=" << properties.multiProcessorCount
              << " actual_kernel=" << selected_kernel << " checked_rows=" << metrics.checked_rows
              << " checked_elements=" << metrics.checked_elements
              << " checked_lse_rows=" << metrics.checked_lse_rows
              << " maxabs=" << metrics.max_abs_error << " lse_maxabs=" << metrics.max_lse_abs_error
              << '\n';
}

using QrTdmSchedGenericCausalReject = ck_tile::test::Gfx125FmhaTest;

TEST_F(QrTdmSchedGenericCausalReject, NonLocalCausalMaskRejectsFiniteWindow)
{
    // Under -m generic, mask_top_left / mask_bottom_right without a left window select CausalMask
    // (IsLocal == false), whose IsSupportedArgument rejects a finite left window. The dispatch
    // gives no CausalMask (mc) instance such a call: a finite left window runs a GenericMask (mg)
    // instance where one is linked (D128 Q=512 on qr_tdm_sched) and fails (-1) with no kernel
    // selected where none is (D192, and D128 on the linked qr_tdm_pingpong mc fallbacks: Q=64 < 128
    // or unaligned o_ptr), while valid shifted-right causal (window_size_left < 0 &&
    // window_size_right > 0) falls back cleanly to qr_tdm_pingpong and succeeds.
    constexpr int kRows = 512, kHeads = 2, kDimQ = 192, kDimV = 128;
    const std::vector<int32_t> starts{0, kRows};
    const std::vector<int32_t> short_starts{0, 64};
    const auto q_init = MakeInput(kRows, kHeads, kDimQ, 0);
    const auto k_init = MakeInput(kRows, kHeads, kDimQ, 1);
    const auto v_init = MakeInput(kRows, kHeads, kDimV, 2);
    ck_tile::DeviceMem q_d(q_init.size() * sizeof(Data)), k_d(k_init.size() * sizeof(Data)),
        v_d(v_init.size() * sizeof(Data)),
        o_d((std::size_t(kRows) * kHeads * kDimV + 16) * sizeof(Data)),
        s_d(starts.size() * sizeof(int32_t)), short_s_d(short_starts.size() * sizeof(int32_t));
    q_d.ToDevice(q_init.data());
    k_d.ToDevice(k_init.data());
    v_d.ToDevice(v_init.data());
    s_d.ToDevice(starts.data());
    short_s_d.ToDevice(short_starts.data());

    std::string selected_kernel;
    fmha_fwd_args args{};
    args.selected_kernel_name = &selected_kernel;
    args.q_ptr                = q_d.GetDeviceBuffer();
    args.k_ptr                = k_d.GetDeviceBuffer();
    args.v_ptr                = v_d.GetDeviceBuffer();
    args.o_ptr                = o_d.GetDeviceBuffer();
    args.seqstart_q_ptr       = s_d.GetDeviceBuffer();
    args.seqstart_k_ptr       = s_d.GetDeviceBuffer();
    args.batch                = 1;
    args.nhead_q              = kHeads;
    args.nhead_k              = kHeads;
    args.hdim_q               = kDimQ;
    args.hdim_v               = kDimV;
    args.seqlen_q             = kRows;
    args.seqlen_k             = kRows;
    args.max_seqlen_q         = kRows;
    args.stride_q             = kHeads * kDimQ;
    args.stride_k             = kHeads * kDimQ;
    args.stride_v             = kHeads * kDimV;
    args.stride_o             = kHeads * kDimV;
    args.nhead_stride_q       = kDimQ;
    args.nhead_stride_k       = kDimQ;
    args.nhead_stride_v       = kDimV;
    args.nhead_stride_o       = kDimV;
    args.scale_s              = 1.0f / std::sqrt(float(kDimQ));
    args.mask_type            = static_cast<int>(mask_enum::mask_top_left);
    args.window_size_left     = 128;
    args.window_size_right    = 0;

    fmha_fwd_traits traits{};
    traits.hdim_q        = kDimQ;
    traits.hdim_v        = kDimV;
    traits.data_type     = kDataType;
    traits.is_group_mode = true;
    traits.is_v_rowmajor = true;
    traits.mask_type     = mask_enum::mask_top_left;
    traits.bias_type     = bias_enum::no_bias;
    traits.has_lse       = false;
    traits.qscale_type   = quant_scale_enum::no_scale;

    const float rc = fmha_fwd(traits, args, {nullptr, false, 0, 0, 1});
    EXPECT_LT(rc, 0.0f);
    EXPECT_TRUE(selected_kernel.empty());

    // Confirm the same D192 shape matches qr_tdm_sched when window_size_left < 0.
    args.window_size_left = -1;
    selected_kernel.clear();
    EXPECT_GE(fmha_fwd(traits, args, {nullptr, false, 0, 0, 1}), 0.0f);
    EXPECT_NE(selected_kernel.find("qr_tdm_sched"), std::string::npos);

    // D128 with both qr_tdm_sched (64x128 mc) and the qr_tdm_pingpong mc fallbacks linked:
    traits.hdim_q       = 128;
    traits.hdim_v       = 128;
    args.hdim_q         = 128;
    args.hdim_v         = 128;
    args.stride_q       = kHeads * 128;
    args.stride_k       = kHeads * 128;
    args.stride_v       = kHeads * 128;
    args.stride_o       = kHeads * 128;
    args.nhead_stride_q = args.nhead_stride_k = 128;
    args.nhead_stride_v = args.nhead_stride_o = 128;
    args.scale_s                              = 1.0f / std::sqrt(128.0f);

    // (a) Eligible for qr_tdm_sched (Q=512, aligned O, a window wider than the local windows the
    //     dispatch gives qr_tdm_pingpong): finite left window runs the GenericMask instance.
    args.window_size_left  = 300;
    args.window_size_right = 0;
    selected_kernel.clear();
    EXPECT_GE(fmha_fwd(traits, args, {nullptr, false, 0, 0, 1}), 0.0f);
    EXPECT_NE(selected_kernel.find("qr_tdm_sched"), std::string::npos);
    EXPECT_NE(selected_kernel.find("_mg_"), std::string::npos);

    // (b) Short query (Q=64 < 128) skips qr_tdm_sched in codegen and reaches the qr_tdm_pingpong
    //     fallback: unrestricted causal succeeds on qr_tdm_pingpong, while finite left window
    //     selects no mc instance (-1).
    auto short_args             = args;
    short_args.seqstart_q_ptr   = short_s_d.GetDeviceBuffer();
    short_args.seqstart_k_ptr   = short_s_d.GetDeviceBuffer();
    short_args.seqlen_q         = 64;
    short_args.seqlen_k         = 64;
    short_args.max_seqlen_q     = 64;
    short_args.window_size_left = -1;
    selected_kernel.clear();
    EXPECT_GE(fmha_fwd(traits, short_args, {nullptr, false, 0, 0, 1}), 0.0f);
    EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_vr_"), std::string::npos);

    short_args.window_size_left = 32;
    selected_kernel.clear();
    EXPECT_LT(fmha_fwd(traits, short_args, {nullptr, false, 0, 0, 1}), 0.0f);
    EXPECT_TRUE(selected_kernel.empty());

    // (c) Unaligned O pointer (o_ptr + 2 B) skips qr_tdm_sched's 16B alignment check and reaches
    //     the qr_tdm_pingpong fallback: unrestricted causal succeeds on qr_tdm_pingpong, finite
    //     left window selects no mc instance (-1).
    constexpr int kD128 = 128;
    const auto q128     = MakeInput(kRows, kHeads, kD128, 0);
    const auto k128     = MakeInput(kRows, kHeads, kD128, 1);
    const auto v128     = MakeInput(kRows, kHeads, kD128, 2);
    ASSERT_LE(q128.size() * sizeof(Data), q_d.GetBufferSize());
    ASSERT_LE(k128.size() * sizeof(Data), k_d.GetBufferSize());
    ASSERT_LE(v128.size() * sizeof(Data), v_d.GetBufferSize());
    q_d.ToDevice(q128.data(), q128.size() * sizeof(Data));
    k_d.ToDevice(k128.data(), k128.size() * sizeof(Data));
    v_d.ToDevice(v128.data(), v128.size() * sizeof(Data));
    const float nan                 = std::numeric_limits<float>::quiet_NaN();
    const auto q128_f               = Decode(q128);
    const auto k128_f               = Decode(k128);
    const auto v128_f               = Decode(v128);
    const std::size_t r128          = std::size_t(kHeads) * kD128;
    auto check_d128_fallback_output = [&](std::size_t elem_offset,
                                          int right_win,
                                          const char* label) {
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        std::vector<Data> o_host(std::size_t(kRows) * r128 + 16, ck_tile::type_convert<Data>(nan));
        o_d.FromDevice(o_host.data());
        for(std::size_t i = 0; i < elem_offset; ++i)
            EXPECT_TRUE(std::isnan(ck_tile::type_convert<float>(o_host[i]))) << label;
        const auto o_float = Decode(o_host);
        reference::Sequence seq;
        seq.q               = {q128_f.data(), q128_f.size(), 0, kD128, r128, 1};
        seq.k               = {k128_f.data(), k128_f.size(), 0, kD128, r128, 1};
        seq.v               = {v128_f.data(), v128_f.size(), 0, kD128, r128, 1};
        seq.query_length    = kRows;
        seq.key_length      = kRows;
        seq.query_heads     = kHeads;
        seq.kv_heads        = kHeads;
        seq.query_dimension = kD128;
        seq.value_dimension = kD128;
        seq.score_scale     = args.scale_s;
        seq.is_masked       = [right_win](std::size_t qr, std::size_t kc) {
            return static_cast<int64_t>(kc) > static_cast<int64_t>(qr) + right_win;
        };
        const std::vector<reference::Sequence> seqs{seq};
        const auto expected = reference::Compute(seqs);
        reference::Output actual{{o_float.data(), o_float.size(), elem_offset, kD128, r128, 1},
                                 std::nullopt};
        const reference::AccuracyContract contract{std::is_same_v<Data, ck_tile::half_t> ? 10 : 7,
                                                   64};
        const auto metrics = reference::Compare(seqs, expected, {actual}, {}, contract);
        EXPECT_TRUE(metrics.passed) << label << " maxabs=" << metrics.max_abs_error;
        EXPECT_EQ(metrics.checked_rows, std::size_t(kRows) * kHeads) << label;
    };

    std::vector<Data> nan_fill(std::size_t(kRows) * r128 + 16, ck_tile::type_convert<Data>(nan));
    o_d.ToDevice(nan_fill.data());
    auto unaligned_args             = args;
    unaligned_args.o_ptr            = static_cast<char*>(o_d.GetDeviceBuffer()) + sizeof(Data);
    unaligned_args.window_size_left = -1;
    selected_kernel.clear();
    EXPECT_GE(fmha_fwd(traits, unaligned_args, {nullptr, false, 0, 0, 1}), 0.0f);
    EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_vr_"), std::string::npos);
    check_d128_fallback_output(1u, 0, "unaligned_qr_tdm_pingpong_fallback");

    unaligned_args.window_size_left = 128;
    selected_kernel.clear();
    EXPECT_LT(fmha_fwd(traits, unaligned_args, {nullptr, false, 0, 0, 1}), 0.0f);
    EXPECT_TRUE(selected_kernel.empty());

    // (d) Valid shifted-right causal (window_size_left < 0 && window_size_right > 0) skips
    //     qr_tdm_sched cleanly in codegen and succeeds on the qr_tdm_pingpong CausalMask fallback.
    o_d.ToDevice(nan_fill.data());
    auto shifted_args              = args;
    shifted_args.window_size_left  = -1;
    shifted_args.window_size_right = 16;
    selected_kernel.clear();
    EXPECT_GE(fmha_fwd(traits, shifted_args, {nullptr, false, 0, 0, 1}), 0.0f);
    EXPECT_NE(selected_kernel.find("_qr_tdm_pingpong_vr_"), std::string::npos);
    check_d128_fallback_output(0u, 16, "shifted_right_qr_tdm_pingpong_fallback");
}

INSTANTIATE_TEST_SUITE_P(
    GroupSmallGrid,
    QrTdmSchedGenericM64Forward,
    ::testing::Combine(::testing::Range<std::size_t>(0, kCases.size()), ::testing::Bool()),
    [](const ::testing::TestParamInfo<std::tuple<std::size_t, bool>>& parameter) {
        return std::string(kCases[std::get<0>(parameter.param)].name) +
               (std::get<1>(parameter.param) ? "Lse" : "NoLse");
    });

} // namespace
