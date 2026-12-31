// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck_tile/host/device_memory.hpp"
#include "fmha_reference.hpp"
#include "fmha_test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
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
constexpr int kLength = 4096, kDimension = 64, kTileM = 128, kTileN = 128;
constexpr std::size_t kElements = std::size_t(kLength) * kDimension;
namespace reference             = ck_tile::test::reference;

std::vector<Data> MakeInput(int phase)
{
    std::vector<Data> data(kElements);
    for(int row = 0; row < kLength; ++row)
        for(int dim = 0; dim < kDimension; ++dim)
        {
            const float value =
                0.35f * std::sin((row + 1) * (0.061f + phase * 0.017f) + (dim + 1) * 0.137f) +
                0.11f * std::cos((row + 1) * (dim % 7 + 1) * 0.031f + phase * 0.4f);
            data[std::size_t(row) * kDimension + dim] = ck_tile::type_convert<Data>(value);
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

class QrTdmSchedGenericForward : public ck_tile::test::Gfx125FmhaTest,
                                 public ::testing::WithParamInterface<bool>
{
};

TEST_P(QrTdmSchedGenericForward, GeneratedCausalD64N128FullReference)
{
    const bool lse = GetParam();
    int device     = 0;
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
    ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);
    // Exercise the actual generic mc N128 crossover, not a forced direct launch.
    ASSERT_LE(kLength / kTileM, 8LL * properties.multiProcessorCount);

    const auto q = MakeInput(0), k = MakeInput(1), v = MakeInput(2);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Data> output(kElements, ck_tile::type_convert<Data>(nan));
    std::vector<float> lse_data(kLength, nan);
    ck_tile::DeviceMem q_device(q.size() * sizeof(Data)), k_device(k.size() * sizeof(Data)),
        v_device(v.size() * sizeof(Data)), o_device(output.size() * sizeof(Data)),
        lse_device(lse_data.size() * sizeof(float));
    q_device.ToDevice(q.data());
    k_device.ToDevice(k.data());
    v_device.ToDevice(v.data());
    o_device.ToDevice(output.data());
    lse_device.ToDevice(lse_data.data());

    std::string selected_kernel;
    fmha_fwd_args args{};
    args.selected_kernel_name = &selected_kernel;
    args.q_ptr                = q_device.GetDeviceBuffer();
    args.k_ptr                = k_device.GetDeviceBuffer();
    args.v_ptr                = v_device.GetDeviceBuffer();
    args.o_ptr                = o_device.GetDeviceBuffer();
    args.lse_ptr              = lse ? lse_device.GetDeviceBuffer() : nullptr;
    args.batch = args.nhead_q = args.nhead_k = 1;
    args.hdim_q = args.hdim_v = kDimension;
    args.seqlen_q = args.seqlen_k = args.max_seqlen_q = kLength;
    args.stride_q = args.stride_k = args.stride_v = args.stride_o = kDimension;
    args.nhead_stride_q = args.nhead_stride_k = args.nhead_stride_v = args.nhead_stride_o =
        kElements;
    args.batch_stride_q = args.batch_stride_k = args.batch_stride_v = args.batch_stride_o =
        kElements;
    args.nhead_stride_lse = args.batch_stride_lse = kLength;
    args.scale_s                                  = 1.0f / std::sqrt(float(kDimension));
    args.mask_type                                = static_cast<int>(mask_enum::mask_top_left);
    args.window_size_left                         = -1;
    args.window_size_right                        = 0;
    fmha_fwd_traits traits{};
    traits.hdim_q = traits.hdim_v = kDimension;
    traits.data_type              = kDataType;
    traits.is_group_mode          = false;
    traits.is_v_rowmajor          = true;
    traits.mask_type              = mask_enum::mask_top_left;
    traits.bias_type              = bias_enum::no_bias;
    traits.has_lse                = lse;
    traits.qscale_type            = quant_scale_enum::no_scale;

    const float result = fmha_fwd(traits, args, {nullptr, false, 0, 0, 1});
    ASSERT_GE(result, 0) << "Generated generic mc dispatcher has no supported instance";
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    const std::string expected_kernel =
        std::string("fmha_fwd_d64_") + kDataType +
        "_batch_b128x128x32x64x32x64_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o3_qr_tdm_sched_vr"
        "_npad_nlogits_nbias_mc_" +
        (lse ? "lse" : "nlse") + "_ndropout_nskip_nqscale_ntrload_nsink";
    ASSERT_EQ(selected_kernel, expected_kernel);
    o_device.FromDevice(output.data());
    if(lse)
        lse_device.FromDevice(lse_data.data());

    const auto qf = Decode(q), kf = Decode(k), vf = Decode(v), of = Decode(output);
    reference::Sequence sequence;
    sequence.q            = {qf.data(), qf.size(), 0, kElements, kDimension, 1};
    sequence.k            = {kf.data(), kf.size(), 0, kElements, kDimension, 1};
    sequence.v            = {vf.data(), vf.size(), 0, kElements, kDimension, 1};
    sequence.query_length = sequence.key_length = kLength;
    sequence.query_heads = sequence.kv_heads = 1;
    sequence.query_dimension = sequence.value_dimension = kDimension;
    sequence.score_scale                                = args.scale_s;
    sequence.is_masked = [](std::size_t row, std::size_t key) { return key > row; };
    reference::Output actual{{of.data(), of.size(), 0, kElements, kDimension, 1}, std::nullopt};
    if(lse)
        actual.lse = reference::FloatView{lse_data.data(), lse_data.size(), 0, kLength, 1, 1};
    const std::vector<reference::Sequence> sequences{sequence};
    const auto expected = reference::Compute(sequences);
    const reference::AccuracyContract contract{std::is_same_v<Data, ck_tile::half_t> ? 10 : 7,
                                               kTileN};
    const auto metrics = reference::Compare(sequences, expected, {actual}, {}, contract);
    EXPECT_TRUE(metrics.passed) << "maxabs=" << metrics.max_abs_error
                                << " max_component_ratio=" << metrics.max_component_ratio
                                << " lse_maxabs=" << metrics.max_lse_abs_error;
    EXPECT_EQ(metrics.checked_rows, std::size_t(kLength));
    EXPECT_EQ(metrics.checked_elements, kElements);
    EXPECT_EQ(metrics.checked_lse_rows, lse ? std::size_t(kLength) : 0);
    std::cout << "generic_generated_dispatch dtype=" << kDataType << " lse=" << lse
              << " query_wgs=" << kLength / kTileM << " cus=" << properties.multiProcessorCount
              << " actual_kernel=" << selected_kernel << " checked_rows=" << metrics.checked_rows
              << " checked_elements=" << metrics.checked_elements
              << " checked_lse_rows=" << metrics.checked_lse_rows
              << " maxabs=" << metrics.max_abs_error << " lse_maxabs=" << metrics.max_lse_abs_error
              << '\n';
}

TEST_P(QrTdmSchedGenericForward, GeneratedGroupCausalD128N128AndD192N96SampledReference)
{
    const bool lse = GetParam();
    struct GroupM128Case
    {
        const char* name;
        int dim_q, dim_v, batch, hq, hkv, q_len, k_len, tile_n;
        mask_enum mask;
        int win_l, win_r;
    };
    // B=5, HQ=16, Q=512 -> 320 M128 blocks on a 256-CU topology (the override below), selecting
    // b128x128 for D128 (exercising the v_ballot_b32 rescale skip under CausalMask), b128x96 for
    // D192 causal (K - Q >= 4096 per sequence), and local-window GenericAttentionMask<true, true>
    // (mg) across D64 b128x64 (o3), D128 b128x128 (o1) and D192 b128x64 (o2). The windows stay
    // on qr_tdm_sched: D128's is wider than GFX125_QR_TDM_PINGPONG_LOCAL_WINDOW_KEYS, and D192's
    // case has HQ=14 (280 blocks, inside D192's GFX125_QR_TDM_SCHED_GRID).
    ck_tile::ScopedFmhaFwdTestTopologyOverride guard_256cu{256u, 8u};
    const GroupM128Case group_cases[] = {
        {"D128Group128x128Causal",
         128,
         128,
         5,
         16,
         2,
         512,
         1024,
         128,
         mask_enum::mask_bottom_right,
         -1,
         0},
        {"D192Group128x96Causal",
         192,
         128,
         5,
         16,
         2,
         512,
         4800,
         96,
         mask_enum::mask_bottom_right,
         -1,
         0},
        {"D64Group128x64WindowMg",
         64,
         64,
         5,
         16,
         2,
         512,
         640,
         64,
         mask_enum::window_generic,
         200,
         7},
        {"D128Group128x128WindowMg",
         128,
         128,
         5,
         16,
         2,
         512,
         640,
         128,
         mask_enum::window_generic,
         300,
         7},
        {"D192Group128x64WindowMg",
         192,
         128,
         5,
         14,
         2,
         512,
         640,
         64,
         mask_enum::window_generic,
         200,
         7},
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for(const auto& gc : group_cases)
    {
        SCOPED_TRACE(gc.name);
        std::vector<int32_t> q_starts(gc.batch + 1, 0), k_starts(gc.batch + 1, 0);
        for(int b = 0; b < gc.batch; ++b)
        {
            q_starts[b + 1] = q_starts[b] + gc.q_len;
            k_starts[b + 1] = k_starts[b] + gc.k_len;
        }
        const int total_q       = q_starts.back();
        const int total_k       = k_starts.back();
        const std::size_t q_row = std::size_t(gc.hq) * gc.dim_q;
        const std::size_t k_row = std::size_t(gc.hkv) * gc.dim_q;
        const std::size_t v_row = std::size_t(gc.hkv) * gc.dim_v;
        const std::size_t o_row = std::size_t(gc.hq) * gc.dim_v;

        auto make_packed = [](std::size_t rows, int heads, int dim, int phase) {
            std::vector<Data> buf(rows * heads * dim);
            for(std::size_t r = 0; r < rows; ++r)
                for(int h = 0; h < heads; ++h)
                    for(int d = 0; d < dim; ++d)
                    {
                        const float v =
                            0.31f * std::sin((r + 1) * (0.053f + phase * 0.013f) + d * 0.11f +
                                             h * 0.37f) +
                            0.09f * std::cos((r + 1) * (d % 5 + 1) * 0.029f + h * 0.19f);
                        buf[(r * heads + h) * dim + d] = ck_tile::type_convert<Data>(v);
                    }
            return buf;
        };

        const auto q = make_packed(total_q, gc.hq, gc.dim_q, 0);
        const auto k = make_packed(total_k, gc.hkv, gc.dim_q, 1);
        const auto v = make_packed(total_k, gc.hkv, gc.dim_v, 2);
        std::vector<Data> o(std::size_t(total_q) * o_row, ck_tile::type_convert<Data>(nan));
        std::vector<float> lse_buf(std::size_t(gc.hq) * total_q, nan);

        ck_tile::DeviceMem q_d(q.size() * sizeof(Data)), k_d(k.size() * sizeof(Data)),
            v_d(v.size() * sizeof(Data)), o_d(o.size() * sizeof(Data)),
            lse_d(lse_buf.size() * sizeof(float)), qs_d(q_starts.size() * sizeof(int32_t)),
            ks_d(k_starts.size() * sizeof(int32_t));
        q_d.ToDevice(q.data());
        k_d.ToDevice(k.data());
        v_d.ToDevice(v.data());
        o_d.ToDevice(o.data());
        lse_d.ToDevice(lse_buf.data());
        qs_d.ToDevice(q_starts.data());
        ks_d.ToDevice(k_starts.data());

        std::string selected_kernel;
        fmha_fwd_args args{};
        args.selected_kernel_name = &selected_kernel;
        args.q_ptr                = q_d.GetDeviceBuffer();
        args.k_ptr                = k_d.GetDeviceBuffer();
        args.v_ptr                = v_d.GetDeviceBuffer();
        args.o_ptr                = o_d.GetDeviceBuffer();
        args.lse_ptr              = lse ? lse_d.GetDeviceBuffer() : nullptr;
        args.seqstart_q_ptr       = qs_d.GetDeviceBuffer();
        args.seqstart_k_ptr       = ks_d.GetDeviceBuffer();
        args.batch                = gc.batch;
        args.nhead_q              = gc.hq;
        args.nhead_k              = gc.hkv;
        args.hdim_q               = gc.dim_q;
        args.hdim_v               = gc.dim_v;
        args.seqlen_q             = total_q;
        args.seqlen_k             = total_k;
        args.max_seqlen_q         = gc.q_len;
        args.stride_q             = static_cast<ck_tile::index_t>(q_row);
        args.stride_k             = static_cast<ck_tile::index_t>(k_row);
        args.stride_v             = static_cast<ck_tile::index_t>(v_row);
        args.stride_o             = static_cast<ck_tile::index_t>(o_row);
        args.nhead_stride_q       = gc.dim_q;
        args.nhead_stride_k       = gc.dim_q;
        args.nhead_stride_v       = gc.dim_v;
        args.nhead_stride_o       = gc.dim_v;
        args.batch_stride_q       = static_cast<ck_tile::index_t>(q.size());
        args.batch_stride_k       = static_cast<ck_tile::index_t>(k.size());
        args.batch_stride_v       = static_cast<ck_tile::index_t>(v.size());
        args.batch_stride_o       = static_cast<ck_tile::index_t>(o.size());
        args.nhead_stride_lse     = total_q;
        args.batch_stride_lse     = static_cast<ck_tile::index_t>(lse_buf.size());
        args.scale_s              = 1.0f / std::sqrt(float(gc.dim_q));
        args.mask_type            = static_cast<int>(gc.mask);
        args.window_size_left     = gc.win_l;
        args.window_size_right    = gc.win_r;

        fmha_fwd_traits traits{};
        traits.hdim_q        = gc.dim_q;
        traits.hdim_v        = gc.dim_v;
        traits.data_type     = kDataType;
        traits.is_group_mode = true;
        traits.is_v_rowmajor = true;
        traits.mask_type     = gc.mask;
        traits.bias_type     = bias_enum::no_bias;
        traits.has_lse       = lse;
        traits.qscale_type   = quant_scale_enum::no_scale;

        const float rc = fmha_fwd(traits, args, {nullptr, false, 0, 0, 1});
        ASSERT_GE(rc, 0.0f);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        const std::string expected_tile =
            "b128x" + std::to_string(gc.tile_n) + "x32x" + std::to_string(gc.dim_v);
        ASSERT_NE(selected_kernel.find(expected_tile), std::string::npos) << selected_kernel;
        const char* expected_mask_tag = gc.mask == mask_enum::window_generic ? "_mg_" : "_mc_";
        ASSERT_NE(selected_kernel.find(expected_mask_tag), std::string::npos) << selected_kernel;

        o_d.FromDevice(o.data());
        if(lse)
            lse_d.FromDevice(lse_buf.data());
        const auto qf = Decode(q), kf = Decode(k), vf = Decode(v), of = Decode(o);

        std::vector<reference::Sequence> seqs;
        std::vector<reference::Output> outs;
        for(int s = 0; s < gc.batch; ++s)
        {
            reference::Sequence inp;
            inp.q                  = {qf.data(),
                                      qf.size(),
                                      std::size_t(q_starts[s]) * q_row,
                                      std::size_t(gc.dim_q),
                                      q_row,
                                      1};
            inp.k                  = {kf.data(),
                                      kf.size(),
                                      std::size_t(k_starts[s]) * k_row,
                                      std::size_t(gc.dim_q),
                                      k_row,
                                      1};
            inp.v                  = {vf.data(),
                                      vf.size(),
                                      std::size_t(k_starts[s]) * v_row,
                                      std::size_t(gc.dim_v),
                                      v_row,
                                      1};
            inp.query_length       = gc.q_len;
            inp.key_length         = gc.k_len;
            inp.query_heads        = gc.hq;
            inp.kv_heads           = gc.hkv;
            inp.query_dimension    = gc.dim_q;
            inp.value_dimension    = gc.dim_v;
            inp.score_scale        = args.scale_s;
            inp.sampled_query_rows = {
                0, 15, 16, 31, 32, 47, 48, 63, 64, 79, 80, 95, 96, 111, 112, 127, 128, 255, 511};
            const int64_t align = int64_t(gc.k_len) - gc.q_len;
            inp.is_masked       = [align, left = gc.win_l, right = gc.win_r](std::size_t qr,
                                                                       std::size_t kc) {
                const int64_t center = static_cast<int64_t>(qr) + align;
                const int64_t col    = static_cast<int64_t>(kc);
                return (left >= 0 && col < center - left) || (right >= 0 && col > center + right);
            };
            seqs.push_back(std::move(inp));
            reference::Output out_s{{of.data(),
                                     of.size(),
                                     std::size_t(q_starts[s]) * o_row,
                                     std::size_t(gc.dim_v),
                                     o_row,
                                     1},
                                    std::nullopt};
            if(lse)
                out_s.lse = reference::FloatView{lse_buf.data(),
                                                 lse_buf.size(),
                                                 std::size_t(q_starts[s]),
                                                 std::size_t(total_q),
                                                 1,
                                                 1};
            outs.push_back(out_s);
        }
        const auto ref = reference::Compute(seqs);
        const reference::AccuracyContract contract{std::is_same_v<Data, ck_tile::half_t> ? 10 : 7,
                                                   static_cast<std::size_t>(gc.tile_n)};
        const auto metrics = reference::Compare(seqs, ref, outs, {}, contract);
        EXPECT_TRUE(metrics.passed) << gc.name << " maxabs=" << metrics.max_abs_error;
        EXPECT_EQ(metrics.checked_rows, std::size_t(gc.batch) * 19u * gc.hq);
    }
}

TEST_P(QrTdmSchedGenericForward, GeneratedCausalD128M128N256AsmSampledReference)
{
    if(ck_tile::get_device_name().compare(0, 7, "gfx1250") != 0)
        GTEST_SKIP() << "gfx1250 device required";

    const bool lse    = GetParam();
    constexpr int kD  = 128;
    constexpr int kHQ = 2, kHKV = 1;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto make_buf   = [](std::size_t rows, int heads, int phase) {
        std::vector<Data> buf(rows * heads * kD);
        for(std::size_t r = 0; r < rows; ++r)
            for(int h = 0; h < heads; ++h)
                for(int d = 0; d < kD; ++d)
                {
                    const float v = 0.29f * std::sin((r + 1) * (0.047f + phase * 0.011f) +
                                                     d * 0.09f + h * 0.31f) +
                                    0.08f * std::cos((r + 1) * (d % 7 + 1) * 0.023f + h * 0.17f);
                    buf[(r * heads + h) * kD + d] = ck_tile::type_convert<Data>(v);
                }
        return buf;
    };
    auto run_m256_case = [&](bool group_mode,
                             mask_enum mask,
                             const std::vector<int32_t>& q_starts,
                             const std::vector<int32_t>& k_starts,
                             int max_q,
                             const char* expected_mode_tag,
                             std::uint8_t expect_c_sz_when_hc4,
                             std::uint8_t expect_c_q_when_hc4) {
        const int batch   = static_cast<int>(q_starts.size()) - 1;
        const int total_q = q_starts.back(), total_k = k_starts.back();
        const auto q = make_buf(total_q, kHQ, 0), k = make_buf(total_k, kHKV, 1),
                   v = make_buf(total_k, kHKV, 2);
        std::vector<Data> o(q.size(), ck_tile::type_convert<Data>(nan));
        std::vector<float> lse_buf(std::size_t(kHQ) * total_q, nan);
        ck_tile::DeviceMem q_d(q.size() * sizeof(Data)), k_d(k.size() * sizeof(Data)),
            v_d(v.size() * sizeof(Data)), o_d(o.size() * sizeof(Data)),
            lse_d(lse_buf.size() * sizeof(float)), qs_d(q_starts.size() * sizeof(int32_t)),
            ks_d(k_starts.size() * sizeof(int32_t));
        q_d.ToDevice(q.data());
        k_d.ToDevice(k.data());
        v_d.ToDevice(v.data());
        o_d.ToDevice(o.data());
        lse_d.ToDevice(lse_buf.data());
        qs_d.ToDevice(q_starts.data());
        ks_d.ToDevice(k_starts.data());

        std::string selected_kernel;
        fmha_fwd_args args{};
        args.selected_kernel_name = &selected_kernel;
        args.q_ptr                = q_d.GetDeviceBuffer();
        args.k_ptr                = k_d.GetDeviceBuffer();
        args.v_ptr                = v_d.GetDeviceBuffer();
        args.o_ptr                = o_d.GetDeviceBuffer();
        args.lse_ptr              = lse ? lse_d.GetDeviceBuffer() : nullptr;
        args.seqstart_q_ptr       = group_mode ? qs_d.GetDeviceBuffer() : nullptr;
        args.seqstart_k_ptr       = group_mode ? ks_d.GetDeviceBuffer() : nullptr;
        args.batch                = batch;
        args.nhead_q              = kHQ;
        args.nhead_k              = kHKV;
        args.hdim_q = args.hdim_v = kD;
        args.seqlen_q             = total_q;
        args.seqlen_k             = total_k;
        args.max_seqlen_q         = max_q;
        args.stride_q = args.stride_o = kHQ * kD;
        args.stride_k = args.stride_v = kHKV * kD;
        args.nhead_stride_q = args.nhead_stride_k = args.nhead_stride_v = args.nhead_stride_o = kD;
        args.batch_stride_q = args.batch_stride_o = static_cast<ck_tile::index_t>(q.size());
        args.batch_stride_k = args.batch_stride_v = static_cast<ck_tile::index_t>(k.size());
        args.nhead_stride_lse                     = total_q;
        args.batch_stride_lse                     = kHQ * total_q;
        args.scale_s                              = 1.0f / std::sqrt(float(kD));
        args.mask_type                            = static_cast<int>(mask);
        args.window_size_left                     = -1;
        args.window_size_right                    = 0;
        fmha_fwd_traits traits{};
        traits.hdim_q        = kD;
        traits.hdim_v        = kD;
        traits.data_type     = kDataType;
        traits.is_group_mode = group_mode;
        traits.is_v_rowmajor = true;
        traits.mask_type     = mask;
        traits.bias_type     = bias_enum::no_bias;
        traits.has_lse       = lse;
        traits.qscale_type   = quant_scale_enum::no_scale;
        ASSERT_GE(fmha_fwd(traits, args, {nullptr, false, 0, 0, 1}), 0.0f);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_NE(selected_kernel.find(expected_mode_tag), std::string::npos) << selected_kernel;
        ASSERT_NE(selected_kernel.find("_b128x256x32x128x32x128_r4x1x1_"), std::string::npos)
            << selected_kernel;
        ASSERT_NE(selected_kernel.find(ck_tile::get_max_cluster_size() >= 2 ? "_o1_hc4_qr_tdm_asm_"
                                                                            : "_o1_qr_tdm_asm_"),
                  std::string::npos)
            << selected_kernel;
        ASSERT_NE(selected_kernel.find(mask == mask_enum::no_mask ? "_nmask_" : "_mc_"),
                  std::string::npos)
            << selected_kernel;
        if(ck_tile::get_max_cluster_size() >= 4)
        {
            const auto [num_cus, _] = ck_tile::GetFmhaFwdCuXccTopology();
            const bool dq           = ck_tile::CanUseFmhaFwdAsmDoubleQ(
                true, batch, kHQ, max_q, kD, 128, 128, false, num_cus);
            const auto shape =
                ck_tile::SelectFmhaFwdAsmClusterShape(4,
                                                      true,
                                                      false,
                                                      group_mode,
                                                      mask != mask_enum::no_mask,
                                                      kHQ,
                                                      kHQ / kHKV,
                                                      max_q,
                                                      group_mode ? 0 : total_k,
                                                      128,
                                                      dq,
                                                      group_mode,
                                                      group_mode,
                                                      args.window_size_left,
                                                      args.window_size_right,
                                                      mask == mask_enum::mask_top_left,
                                                      mask == mask_enum::mask_bottom_right,
                                                      ck_tile::GetFmhaFwdMaxClusterSize());
            EXPECT_EQ(shape.cluster_size, expect_c_sz_when_hc4)
                << expected_mode_tag << " " << selected_kernel;
            EXPECT_EQ(shape.cluster_q, expect_c_q_when_hc4)
                << expected_mode_tag << " " << selected_kernel;
        }

        o_d.FromDevice(o.data());
        if(lse)
            lse_d.FromDevice(lse_buf.data());
        const auto qf = Decode(q), kf = Decode(k), vf = Decode(v), of = Decode(o);
        std::vector<reference::Sequence> seqs;
        std::vector<reference::Output> outs;
        for(int s = 0; s < batch; ++s)
        {
            const int ql = q_starts[s + 1] - q_starts[s], kl = k_starts[s + 1] - k_starts[s];
            reference::Sequence inp{};
            inp.q               = {qf.data(),
                                   qf.size(),
                                   std::size_t(q_starts[s]) * kHQ * kD,
                                   kD,
                                   std::size_t(kHQ) * kD,
                                   1};
            inp.k               = {kf.data(),
                                   kf.size(),
                                   std::size_t(k_starts[s]) * kHKV * kD,
                                   kD,
                                   std::size_t(kHKV) * kD,
                                   1};
            inp.v               = {vf.data(),
                                   vf.size(),
                                   std::size_t(k_starts[s]) * kHKV * kD,
                                   kD,
                                   std::size_t(kHKV) * kD,
                                   1};
            inp.query_length    = ql;
            inp.key_length      = kl;
            inp.query_heads     = kHQ;
            inp.kv_heads        = kHKV;
            inp.query_dimension = kD;
            inp.value_dimension = kD;
            inp.score_scale     = args.scale_s;
            if(ql > 32768)
            {
                inp.sampled_query_rows = {0,   63,  64,  127,   128,   191,   192,   255,  256,
                                          257, 273, 290, 319,   320,   341,   358,   383,  384,
                                          447, 448, 511, 32831, 32832, 32959, 32960, 33023};
            }
            else if(ql == 32768)
            {
                inp.sampled_query_rows = {0,   1,     15,    16,    34,    63,   64,
                                          85,  102,   127,   128,   191,   192,  255,
                                          256, 32575, 32576, 32703, 32704, 32767};
            }
            else
            {
                inp.sampled_query_rows = {0,
                                          1,
                                          17,
                                          34,
                                          63,
                                          64,
                                          85,
                                          102,
                                          127,
                                          128,
                                          191,
                                          192,
                                          255,
                                          256,
                                          16191,
                                          16192,
                                          16319,
                                          16320,
                                          16383};
            }
            const int64_t align = (mask == mask_enum::mask_bottom_right) ? int64_t(kl) - ql : 0;
            inp.is_masked       = [mask, align](std::size_t qr, std::size_t kc) {
                return mask != mask_enum::no_mask &&
                       static_cast<int64_t>(kc) > static_cast<int64_t>(qr) + align;
            };
            seqs.push_back(std::move(inp));
            reference::Output out_s{{of.data(),
                                     of.size(),
                                     std::size_t(q_starts[s]) * kHQ * kD,
                                     kD,
                                     std::size_t(kHQ) * kD,
                                     1},
                                    std::nullopt};
            if(lse)
                out_s.lse = reference::FloatView{lse_buf.data(),
                                                 lse_buf.size(),
                                                 std::size_t(q_starts[s]),
                                                 std::size_t(total_q),
                                                 1,
                                                 1};
            outs.push_back(out_s);
        }
        const auto ref = reference::Compute(seqs);
        const reference::AccuracyContract contract{std::is_same_v<Data, ck_tile::half_t> ? 10 : 7,
                                                   128u};
        const auto metrics = reference::Compare(seqs, ref, outs, {}, contract);
        EXPECT_TRUE(metrics.passed)
            << expected_mode_tag << " M128xN256 ASM maxabs=" << metrics.max_abs_error;
    };

    // 1. Batch top-left causal at Q=K=32768 (1 * 2 * 128 = 256 M256 blocks >= num_cus, R=2
    // (2,2,1)).
    run_m256_case(
        false, mask_enum::mask_top_left, {0, 32768}, {0, 32768}, 32768, "_batch_", 4u, 2u);
    // 2. Group bottom-right causal with Q=[33024, 32768], K=[32768, 32768] (align=-256 on seq 0
    //    masks all of M128 q_tiles 0..1 rows 0..255, exercising GenericAttentionMask empty-range
    //    early exit and l==0 O=0/LSE=-inf guard on M128xN256 ASM, R=2 (2,1,1)).
    run_m256_case(true,
                  mask_enum::mask_bottom_right,
                  {0, 33024, 65792},
                  {0, 32768, 65536},
                  33024,
                  "_group_",
                  2u,
                  1u);
    // 3. Batch unmasked (-m generic NoMask = GenericAttentionMask<false, false>) at Q=32768,
    //    K=16513 (kN=256 -> N=65 tiles, partial tail K tile, R=2 (2,2,1) on M128xN256 ASM).
    run_m256_case(false, mask_enum::no_mask, {0, 32768}, {0, 16513}, 32768, "_batch_", 4u, 2u);
    // 4. Group unmasked (-m generic NoMask) with Q=[16384, 16384], K=[16513, 16513] (256 M256
    //    grid blocks >= num_cus, kN=256 -> N=65 tiles, R=2 (2,1,1) on M128xN256 ASM).
    run_m256_case(
        true, mask_enum::no_mask, {0, 16384, 32768}, {0, 16513, 33026}, 16384, "_group_", 2u, 1u);
}

INSTANTIATE_TEST_SUITE_P(FullCausal,
                         QrTdmSchedGenericForward,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& parameter) {
                             return parameter.param ? "Lse" : "NoLse";
                         });

} // namespace
