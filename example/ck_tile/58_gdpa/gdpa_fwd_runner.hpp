// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/host.hpp"
#include "gdpa_fwd.hpp"
#include "mask.hpp"
#include "utils.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

enum class gdpa_fwd_result
{
    success,
    failure,      // the output differs from the reference
    no_instance,  // no GDPA instance takes the arguments
    invalid_args, // the arguments make no problem
};

struct gdpa_fwd_problem
{
    mode_enum mode = mode_enum::group;
    int batch      = 2;
    int nhead_q    = 3;
    int nhead_k    = -1; // -1: nhead_q
    std::vector<int> seqlen_q{1024};
    std::vector<int> seqlen_k{-1}; // -1: seqlen_q
    int hdim               = 128;
    float scale            = 1.f;
    std::string activation = "fast_gelu";
    // an activation a query head (names; empty: `activation` for every head)
    std::vector<std::string> head_activations;
    // P = act(scale S) * out_scale, and the mask (gdpa_fwd_args)
    float out_scale = 1.f;
    mask_info mask;
    // the fused norms (gdpa_fwd_traits), with weights (and a bias) or not, and a residual
    // past the RMS norm
    bool prenorm          = false;
    bool norm_weights     = false;
    bool prenorm_residual = false; // O = Q + RMSNorm(...): the block's residual
    float norm_eps        = 1e-5f;
    // Q encoding tables (gdpa_fwd_args::q_encoding_ptr): this many, of random rows and
    // buckets, every other one with a row a head
    int q_encodings = 0;
    // Batches on shared keys (gdpa_fwd_args::kv_batch_ptr, group mode): n > 0, every n
    // batches in a row take one batch of keys; n < 0, batch b takes key batch b modulo the
    // key batches (ceil(batch / |n|) of them), so no two in a row share; 0: a batch its own.
    int kv_share = 0;
};

struct gdpa_fwd_run_config
{
    int verify       = 1;    // 0: none, 1: CPU reference
    std::string init = "nf"; // uf: uniform floats, ui: uniform integers, nf: normal floats
    uint32_t seed    = 11939;
    int warmup       = 5;
    int repeat       = 20;
    bool print_kname = false;               // the selected instance's name in the result line
    std::string* selected_kernel = nullptr; // set to the selected instance's name
};

// an activation's ck_tile::AttentionActivationId, -1: no such activation
inline int32_t gdpa_fwd_activation_id(const std::string& name)
{
    static const char* const names[] = {"raw",
                                        "gelu",
                                        "gelu_approx",
                                        "fast_gelu",
                                        "leaky_relu",
                                        "relu",
                                        "fast_gelu_bf16",
                                        "silu",
                                        "fast_silu",
                                        "hardswish",
                                        "relu_square"};
    for(int32_t i = 0; i < ck_tile::kAttentionActivationIds; ++i)
        if(name == names[i])
            return i;
    return -1;
}

// The relative L2 error the reference allows: P rounded to the input type, its products summed
// in fp32 in another order.
inline double gdpa_fwd_tolerance(const std::string& prec) { return prec == "fp16" ? 2e-3 : 1e-2; }

template <typename DataType>
struct gdpa_fwd_type_name;
template <>
struct gdpa_fwd_type_name<GdpaFwdFp16>
{
    static constexpr const char* value = "fp16";
};
template <>
struct gdpa_fwd_type_name<GdpaFwdBf16>
{
    static constexpr const char* value = "bf16";
};

template <typename T>
void gdpa_fwd_fill(std::vector<T>& x, const std::string& init, float sigma, uint32_t seed)
{
    if(init == "uf")
        ck_tile::FillUniformDistribution<T>{-sigma, sigma, seed}(x.begin(), x.end());
    else if(init == "ui")
        ck_tile::FillUniformDistributionIntegerValue<T>{-2.f, 2.f, seed}(x.begin(), x.end());
    else
        ck_tile::FillNormalDistribution<T>{0.f, sigma * sigma, seed, true}(x.begin(), x.end());
}

// Runs GDPA on p, checks it against the CPU reference when c.verify, and prints a result line.
template <typename DataTypeConfig>
gdpa_fwd_result run_gdpa_fwd(const gdpa_fwd_problem& p, const gdpa_fwd_run_config& c)
{
    using T           = typename GdpaFwdTypeConfig<DataTypeConfig>::QDataType;
    const char* prec  = gdpa_fwd_type_name<DataTypeConfig>::value;
    const int nhead_k = p.nhead_k < 0 ? p.nhead_q : p.nhead_k;
    const auto seqlen_k_arg =
        (p.seqlen_k.size() == 1 && p.seqlen_k[0] < 0) ? p.seqlen_q : p.seqlen_k;
    const auto seqlens_q = expand_seqlens(p.seqlen_q, p.batch, p.mode);
    // (batches on shared keys: the key batches, and each batch's)
    const int kv_share    = p.mode == mode_enum::group ? std::abs(p.kv_share) : 0;
    const int key_batches = kv_share > 0 ? (p.batch + kv_share - 1) / kv_share : p.batch;
    std::vector<int32_t> kv_batch(std::max(p.batch, 0));
    for(int b = 0; b < p.batch; ++b)
        kv_batch[b] = kv_share == 0 ? b : (p.kv_share > 0 ? b / kv_share : b % key_batches);
    const auto seqlens_k = expand_seqlens(seqlen_k_arg, key_batches, p.mode);
    if(p.batch <= 0 || p.nhead_q <= 0 || nhead_k <= 0 || p.nhead_q % nhead_k != 0 || !seqlens_q ||
       !seqlens_k || p.hdim <= 0 || gdpa_fwd_activation_id(p.activation) < 0 ||
       (!p.head_activations.empty() && static_cast<int>(p.head_activations.size()) != p.nhead_q) ||
       p.q_encodings < 0 || p.q_encodings > gdpa_fwd_args::kQEncodings)
    {
        std::cerr << "invalid arguments" << std::endl;
        return gdpa_fwd_result::invalid_args;
    }
    const auto seqstart_q  = to_seqstarts(*seqlens_q);
    const auto seqstart_k  = to_seqstarts(*seqlens_k);
    const int rows_q       = seqstart_q.back();
    const int rows_k       = seqstart_k.back();
    const int max_seqlen_q = *std::max_element(seqlens_q->begin(), seqlens_q->end());
    const int max_seqlen_k = *std::max_element(seqlens_k->begin(), seqlens_k->end());
    const int d            = p.hdim;

    // [rows, nhead, d] each, the batches' rows one after another
    std::vector<T> q(static_cast<size_t>(rows_q) * p.nhead_q * d);
    std::vector<T> k(static_cast<size_t>(rows_k) * nhead_k * d);
    std::vector<T> v(static_cast<size_t>(rows_k) * nhead_k * d);
    std::vector<T> o(static_cast<size_t>(rows_q) * p.nhead_q * d);
    gdpa_fwd_fill(q, c.init, 0.5f, c.seed);
    gdpa_fwd_fill(k, c.init, 0.5f, c.seed + 1);
    gdpa_fwd_fill(v, c.init, 1.f, c.seed + 2);

    ck_tile::DeviceMem q_buf(q.size() * sizeof(T)), k_buf(k.size() * sizeof(T)),
        v_buf(v.size() * sizeof(T)), o_buf(o.size() * sizeof(T));
    ck_tile::DeviceMem seqstart_q_buf(seqstart_q.size() * sizeof(int32_t));
    ck_tile::DeviceMem seqstart_k_buf(seqstart_k.size() * sizeof(int32_t));
    q_buf.ToDevice(q.data());
    k_buf.ToDevice(k.data());
    v_buf.ToDevice(v.data());
    seqstart_q_buf.ToDevice(seqstart_q.data());
    seqstart_k_buf.ToDevice(seqstart_k.data());
    ck_tile::DeviceMem kv_batch_buf(std::max<size_t>(kv_batch.size(), 1) * sizeof(int32_t));
    if(kv_share > 0)
        kv_batch_buf.ToDevice(kv_batch.data());
    o_buf.SetBytePattern(0xff); // NaN: rows the kernel leaves unwritten fail the check

    // the norms' weights and bias [nhead_q * d] (around 1 and 0); the residual, Q
    const size_t row_values = static_cast<size_t>(p.nhead_q) * d;
    std::vector<T> rms_w, ln_w, ln_b, residual;
    if(p.norm_weights && p.prenorm)
    {
        rms_w.resize(row_values);
        gdpa_fwd_fill(rms_w, "uf", 0.5f, c.seed + 3);
        for(auto& w : rms_w)
            w = ck_tile::type_convert<T>(1.f + ck_tile::type_convert<float>(w));
    }
    if(p.norm_weights && p.prenorm)
    {
        ln_w.resize(row_values);
        ln_b.resize(row_values);
        gdpa_fwd_fill(ln_w, "uf", 0.5f, c.seed + 4);
        gdpa_fwd_fill(ln_b, "uf", 0.25f, c.seed + 5);
        for(auto& w : ln_w)
            w = ck_tile::type_convert<T>(1.f + ck_tile::type_convert<float>(w));
    }
    const auto buf_bytes = [](const std::vector<T>& x) {
        return std::max<size_t>(x.size(), 1) * sizeof(T);
    };
    ck_tile::DeviceMem rms_w_buf(buf_bytes(rms_w)), ln_w_buf(buf_bytes(ln_w)),
        ln_b_buf(buf_bytes(ln_b));
    if(!rms_w.empty())
        rms_w_buf.ToDevice(rms_w.data());
    if(!ln_w.empty())
    {
        ln_w_buf.ToDevice(ln_w.data());
        ln_b_buf.ToDevice(ln_b.data());
    }

    const bool group = p.mode == mode_enum::group;
    std::vector<int32_t> head_acts;
    for(const auto& name : p.head_activations)
    {
        head_acts.push_back(gdpa_fwd_activation_id(name));
        if(head_acts.back() < 0)
        {
            std::cerr << "invalid arguments" << std::endl;
            return gdpa_fwd_result::invalid_args;
        }
    }
    const int32_t act_id = gdpa_fwd_activation_id(p.activation);
    ck_tile::DeviceMem head_acts_buf(std::max<std::size_t>(head_acts.size(), 1) * sizeof(int32_t));
    if(!head_acts.empty())
        head_acts_buf.ToDevice(head_acts.data());
    gdpa_fwd_traits traits{d, d, prec, group, ck_tile::BlockAttentionActivationEnum::FAST_GELU};
    traits.fused_prenorm = p.prenorm;
    gdpa_fwd_args args{};
    args.q_ptr          = q_buf.GetDeviceBuffer();
    args.k_ptr          = k_buf.GetDeviceBuffer();
    args.v_ptr          = v_buf.GetDeviceBuffer();
    args.o_ptr          = o_buf.GetDeviceBuffer();
    args.seqstart_q_ptr = group ? seqstart_q_buf.GetDeviceBuffer() : nullptr;
    args.seqstart_k_ptr = group ? seqstart_k_buf.GetDeviceBuffer() : nullptr;
    args.seqlen_q       = group ? rows_q : max_seqlen_q;
    args.seqlen_k       = group ? rows_k : max_seqlen_k;
    args.batch          = p.batch;
    args.key_batches    = kv_share > 0 ? key_batches : 0;
    args.kv_batch_ptr =
        kv_share > 0 ? static_cast<const int32_t*>(kv_batch_buf.GetDeviceBuffer()) : nullptr;
    args.max_seqlen_q         = max_seqlen_q;
    args.max_seqlen_k         = max_seqlen_k;
    args.hdim_q               = d;
    args.hdim_v               = d;
    args.nhead_q              = p.nhead_q;
    args.nhead_k              = nhead_k;
    args.scale_s              = p.scale;
    args.stride_q             = p.nhead_q * d;
    args.stride_k             = nhead_k * d;
    args.stride_v             = nhead_k * d;
    args.stride_o             = p.nhead_q * d;
    args.nhead_stride_q       = d;
    args.nhead_stride_k       = d;
    args.nhead_stride_v       = d;
    args.nhead_stride_o       = d;
    args.batch_stride_q       = max_seqlen_q * p.nhead_q * d;
    args.batch_stride_k       = max_seqlen_k * nhead_k * d;
    args.batch_stride_v       = max_seqlen_k * nhead_k * d;
    args.batch_stride_o       = max_seqlen_q * p.nhead_q * d;
    args.rms_norm_weight_ptr  = rms_w.empty() ? nullptr : rms_w_buf.GetDeviceBuffer();
    args.layernorm_weight_ptr = ln_w.empty() ? nullptr : ln_w_buf.GetDeviceBuffer();
    args.layernorm_bias_ptr   = ln_b.empty() ? nullptr : ln_b_buf.GetDeviceBuffer();
    args.prenorm_residual     = p.prenorm_residual;
    // (the layer norm's eps twice the RMS norm's: one taken for the other shows)
    args.rms_norm_eps      = p.norm_eps;
    args.layernorm_eps     = 2 * p.norm_eps;
    args.out_scale         = p.out_scale;
    args.mask_type         = static_cast<ck_tile::index_t>(p.mask.type);
    args.window_size_left  = p.mask.left;
    args.window_size_right = p.mask.right;
    args.activation_id     = act_id;
    args.head_activation_ptr =
        head_acts.empty() ? nullptr : static_cast<const int32_t*>(head_acts_buf.GetDeviceBuffer());
    // (the fused norms on more than three heads: the kernel's scratch)
    const std::size_t scratch_floats =
        p.prenorm ? gdpa_fwd_norm_scratch_floats(p.nhead_q, group ? rows_q : p.batch * max_seqlen_q)
                  : 0;
    ck_tile::DeviceMem norm_scratch_buf(scratch_floats * sizeof(float));
    args.norm_scratch_ptr = scratch_floats > 0 ? norm_scratch_buf.GetDeviceBuffer() : nullptr;
    // The Q encoding tables: table t has 37 + t buckets, a row a head when t is odd, and a
    // random bucket each query row.
    std::vector<std::vector<T>> enc_tables(p.q_encodings);
    std::vector<std::vector<int32_t>> enc_buckets(p.q_encodings);
    std::vector<std::unique_ptr<ck_tile::DeviceMem>> enc_bufs;
    const auto enc_buckets_of = [](int t) { return 37 + t; };
    const auto enc_heads_of   = [&](int t) { return t % 2 == 1 ? p.nhead_q : 1; };
    for(int t = 0; t < p.q_encodings; ++t)
    {
        enc_tables[t].resize(static_cast<size_t>(enc_buckets_of(t)) * enc_heads_of(t) * d);
        gdpa_fwd_fill(enc_tables[t], c.init, 0.25f, c.seed + 16 + t);
        enc_buckets[t].resize(static_cast<size_t>(rows_q));
        uint32_t state = c.seed + 97 * (t + 1);
        for(auto& bucket : enc_buckets[t])
        {
            state  = state * 1664525u + 1013904223u;
            bucket = static_cast<int32_t>((state >> 8) % enc_buckets_of(t));
        }
        enc_bufs.push_back(std::make_unique<ck_tile::DeviceMem>(enc_tables[t].size() * sizeof(T)));
        enc_bufs.back()->ToDevice(enc_tables[t].data());
        args.q_encoding_ptr[t] = enc_bufs.back()->GetDeviceBuffer();
        enc_bufs.push_back(
            std::make_unique<ck_tile::DeviceMem>(enc_buckets[t].size() * sizeof(int32_t)));
        enc_bufs.back()->ToDevice(enc_buckets[t].data());
        args.q_encoding_bucket_ptr[t] =
            static_cast<const int32_t*>(enc_bufs.back()->GetDeviceBuffer());
        args.q_encoding_stride[t]       = enc_heads_of(t) * d;
        args.q_encoding_nhead_stride[t] = enc_heads_of(t) > 1 ? d : 0;
    }
    std::string kname;
    args.selected_kernel_name = &kname;

    // the result line, in tile_example_fmha_fwd's style
    std::cout << "[" << prec << "|" << p.mode << "] b:" << p.batch << ", h:" << p.nhead_q << "/"
              << nhead_k << ", s:" << max_seqlen_q << "/" << max_seqlen_k << ", d:" << d << "/" << d
              << ", scale_s:" << p.scale << ", mask:" << p.mask << ", act:" << p.activation
              << ", prenorm:" << p.prenorm << ", norm_weights:" << p.norm_weights
              << ", prenorm_residual:" << p.prenorm_residual << ", q_enc:" << p.q_encodings
              << ", kv_share:" << p.kv_share << std::flush;

    // one untimed run for the check (it prints the instance's name at log level 1), then the
    // timed ones
    const float r =
        gdpa_fwd(traits, args, ck_tile::stream_config{nullptr, false, c.print_kname ? 1 : 0});
    if(r < 0)
    {
        std::cout << ", not supported yet" << std::endl;
        return gdpa_fwd_result::no_instance;
    }
    o_buf.FromDevice(o.data());
    const float ave_time =
        c.repeat > 0
            ? gdpa_fwd(traits, args, ck_tile::stream_config{nullptr, true, 0, c.warmup, c.repeat})
            : 0.f;

    double qk_pairs = 0;
    for(int b = 0; b < p.batch; ++b)
        qk_pairs += static_cast<double>((*seqlens_q)[b]) * (*seqlens_k)[kv_batch[b]];
    const double flop  = 4.0 * qk_pairs * p.nhead_q * d;
    const double bytes = static_cast<double>(q.size() + k.size() + v.size() + o.size()) * sizeof(T);
    if(c.repeat > 0)
        std::cout << std::fixed << ", " << std::setprecision(3) << ave_time << " ms, "
                  << std::setprecision(2) << (ave_time > 0 ? flop / 1e9 / ave_time : 0.0)
                  << " TFlops, " << std::setprecision(2)
                  << (ave_time > 0 ? bytes / 1e6 / ave_time : 0.0) << " GB/s" << std::flush;
    if(c.selected_kernel != nullptr)
        *c.selected_kernel = kname;

    if(c.verify == 0)
    {
        std::cout << std::endl;
        return gdpa_fwd_result::success;
    }
    const int n = static_cast<int>(row_values);
    // (the reference's Q with its encodings: added in fp32, rounded once)
    if(p.q_encodings > 0)
    {
        for(int row = 0; row < rows_q; ++row)
            for(int h = 0; h < p.nhead_q; ++h)
                for(int j = 0; j < d; ++j)
                {
                    const size_t at = (static_cast<size_t>(row) * p.nhead_q + h) * d + j;
                    float sum       = ck_tile::type_convert<float>(q[at]);
                    for(int t = 0; t < p.q_encodings; ++t)
                        sum += ck_tile::type_convert<float>(
                            enc_tables[t]
                                      [(static_cast<size_t>(enc_buckets[t][row]) * enc_heads_of(t) +
                                        (enc_heads_of(t) > 1 ? h : 0)) *
                                           d +
                                       j]);
                    q[at] = ck_tile::type_convert<T>(sum);
                }
    }
    if(p.prenorm_residual)
        residual = q; // (the reference's copy: q becomes its layer norm below)
    if(p.prenorm)
        q = ck_tile::reference_gdpa_layernorm(q.data(),
                                              static_cast<size_t>(rows_q),
                                              n,
                                              2 * p.norm_eps,
                                              ln_w.empty() ? nullptr : ln_w.data(),
                                              ln_b.empty() ? nullptr : ln_b.data());
    // (batches on shared keys: the reference takes each batch's keys laid out for it)
    std::vector<T> k_of_batches, v_of_batches;
    std::vector<int32_t> seqstart_k_of_batches{0};
    if(kv_share > 0)
    {
        const size_t row = static_cast<size_t>(nhead_k) * d;
        for(int b = 0; b < p.batch; ++b)
        {
            const size_t first = static_cast<size_t>(seqstart_k[kv_batch[b]]) * row;
            const size_t last  = static_cast<size_t>(seqstart_k[kv_batch[b] + 1]) * row;
            k_of_batches.insert(k_of_batches.end(), k.begin() + first, k.begin() + last);
            v_of_batches.insert(v_of_batches.end(), v.begin() + first, v.begin() + last);
            seqstart_k_of_batches.push_back(seqstart_k_of_batches.back() +
                                            (*seqlens_k)[kv_batch[b]]);
        }
    }
    std::vector<float> ref(o.size());
    ck_tile::reference_gdpa(q.data(),
                            kv_share > 0 ? k_of_batches.data() : k.data(),
                            kv_share > 0 ? v_of_batches.data() : v.data(),
                            ref.data(),
                            seqstart_q,
                            kv_share > 0 ? seqstart_k_of_batches : seqstart_k,
                            p.nhead_q,
                            nhead_k,
                            d,
                            d,
                            p.scale,
                            act_id,
                            head_acts,
                            p.out_scale,
                            p.mask.type != mask_enum::no_mask ? p.mask.left : -1,
                            p.mask.type != mask_enum::no_mask ? p.mask.right : -1,
                            p.mask.type == mask_enum::mask_bottom_right);
    if(p.prenorm)
        ck_tile::reference_gdpa_rms_norm(ref.data(),
                                         p.prenorm ? q.data() : nullptr,
                                         static_cast<size_t>(rows_q),
                                         n,
                                         p.norm_eps,
                                         rms_w.empty() ? nullptr : rms_w.data(),
                                         residual.empty() ? nullptr : residual.data());
    double err2 = 0, ref2 = 0, max_err = 0;
    for(size_t i = 0; i < o.size(); ++i)
    {
        const double out = ck_tile::type_convert<float>(o[i]);
        const double e   = out - ref[i];
        err2 += e * e;
        ref2 += static_cast<double>(ref[i]) * ref[i];
        max_err = std::isnan(e) ? NAN : std::max(max_err, std::abs(e));
    }
    const double rel_l2 = std::sqrt(err2) / std::max(std::sqrt(ref2), 1e-30);
    const bool pass     = std::isfinite(rel_l2) && rel_l2 <= gdpa_fwd_tolerance(prec);
    if(!pass)
        std::cerr << std::endl
                  << "OUT Error: Incorrect results! rel_l2:" << std::scientific
                  << std::setprecision(2) << rel_l2 << ", max_err:" << max_err << std::defaultfloat
                  << std::endl;
    std::cout << ", valid:" << (pass ? "y" : "n") << std::flush << std::endl;
    return pass ? gdpa_fwd_result::success : gdpa_fwd_result::failure;
}
