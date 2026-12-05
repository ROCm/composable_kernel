// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/host.hpp"
#include "gdpa_fwd.hpp"
#include "reference_gdpa.hpp"
#include "utils.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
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
    // the fused norms (gdpa_fwd_traits), with weights (and a bias) or not, and a residual
    // past the RMS norm
    bool rms_norm     = false;
    bool q_residual   = false;
    bool layernorm    = false;
    bool norm_weights = false;
    int norm_residual = 0; // 1: a tensor of its own, 2: Q (the tensor the kernel reads)
    float norm_eps    = 1e-5f;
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
    const auto seqlens_k = expand_seqlens(seqlen_k_arg, p.batch, p.mode);
    if(p.batch <= 0 || p.nhead_q <= 0 || nhead_k <= 0 || p.nhead_q % nhead_k != 0 || !seqlens_q ||
       !seqlens_k || p.hdim <= 0 || p.activation != "fast_gelu")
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
    o_buf.SetBytePattern(0xff); // NaN: rows the kernel leaves unwritten fail the check

    // the norms' weights and bias [nhead_q * d] (around 1 and 0) and residual (O's layout)
    const size_t row_values = static_cast<size_t>(p.nhead_q) * d;
    std::vector<T> rms_w, ln_w, ln_b, residual;
    if(p.norm_weights && p.rms_norm)
    {
        rms_w.resize(row_values);
        gdpa_fwd_fill(rms_w, "uf", 0.5f, c.seed + 3);
        for(auto& w : rms_w)
            w = ck_tile::type_convert<T>(1.f + ck_tile::type_convert<float>(w));
    }
    if(p.norm_weights && p.layernorm)
    {
        ln_w.resize(row_values);
        ln_b.resize(row_values);
        gdpa_fwd_fill(ln_w, "uf", 0.5f, c.seed + 4);
        gdpa_fwd_fill(ln_b, "uf", 0.25f, c.seed + 5);
        for(auto& w : ln_w)
            w = ck_tile::type_convert<T>(1.f + ck_tile::type_convert<float>(w));
    }
    if(p.norm_residual == 1)
    {
        residual.resize(o.size());
        gdpa_fwd_fill(residual, c.init, 1.f, c.seed + 6);
    }
    else if(p.norm_residual == 2)
        residual = q; // (the reference's copy: q becomes its layer norm there)
    const auto buf_bytes = [](const std::vector<T>& x) {
        return std::max<size_t>(x.size(), 1) * sizeof(T);
    };
    ck_tile::DeviceMem rms_w_buf(buf_bytes(rms_w)), ln_w_buf(buf_bytes(ln_w)),
        ln_b_buf(buf_bytes(ln_b)),
        residual_buf(p.norm_residual == 1 ? buf_bytes(residual) : sizeof(T));
    if(!rms_w.empty())
        rms_w_buf.ToDevice(rms_w.data());
    if(!ln_w.empty())
    {
        ln_w_buf.ToDevice(ln_w.data());
        ln_b_buf.ToDevice(ln_b.data());
    }
    if(p.norm_residual == 1)
        residual_buf.ToDevice(residual.data());

    const bool group = p.mode == mode_enum::group;
    gdpa_fwd_traits traits{d, d, prec, group, ck_tile::BlockAttentionActivationEnum::FAST_GELU};
    traits.fused_rms_norm       = p.rms_norm;
    traits.fused_q_residual_add = p.q_residual;
    traits.fused_layernorm      = p.layernorm;
    gdpa_fwd_args args{};
    args.q_ptr                = q_buf.GetDeviceBuffer();
    args.k_ptr                = k_buf.GetDeviceBuffer();
    args.v_ptr                = v_buf.GetDeviceBuffer();
    args.o_ptr                = o_buf.GetDeviceBuffer();
    args.seqstart_q_ptr       = group ? seqstart_q_buf.GetDeviceBuffer() : nullptr;
    args.seqstart_k_ptr       = group ? seqstart_k_buf.GetDeviceBuffer() : nullptr;
    args.seqlen_q             = group ? rows_q : max_seqlen_q;
    args.seqlen_k             = group ? rows_k : max_seqlen_k;
    args.batch                = p.batch;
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
    args.norm_residual_ptr    = p.norm_residual == 2   ? args.q_ptr
                                : p.norm_residual == 1 ? residual_buf.GetDeviceBuffer()
                                                       : nullptr;
    // (the layer norm's eps twice the RMS norm's: one taken for the other shows)
    args.rms_norm_eps  = p.norm_eps;
    args.layernorm_eps = 2 * p.norm_eps;
    std::string kname;
    args.selected_kernel_name = &kname;

    // the result line, in tile_example_fmha_fwd's style
    std::cout << "[" << prec << "|" << p.mode << "] b:" << p.batch << ", h:" << p.nhead_q << "/"
              << nhead_k << ", s:" << max_seqlen_q << "/" << max_seqlen_k << ", d:" << d << "/" << d
              << ", scale_s:" << p.scale << ", act:" << p.activation << ", rms_norm:" << p.rms_norm
              << ", q_residual:" << p.q_residual << ", layernorm:" << p.layernorm
              << ", norm_weights:" << p.norm_weights << ", norm_residual:" << p.norm_residual
              << std::flush;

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
        qk_pairs += static_cast<double>((*seqlens_q)[b]) * (*seqlens_k)[b];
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
    if(p.layernorm)
        q = reference_gdpa_layernorm(q.data(),
                                     static_cast<size_t>(rows_q),
                                     n,
                                     2 * p.norm_eps,
                                     ln_w.empty() ? nullptr : ln_w.data(),
                                     ln_b.empty() ? nullptr : ln_b.data());
    std::vector<float> ref(o.size());
    reference_gdpa(q.data(),
                   k.data(),
                   v.data(),
                   ref.data(),
                   seqstart_q,
                   seqstart_k,
                   p.nhead_q,
                   nhead_k,
                   d,
                   d,
                   p.scale);
    if(p.rms_norm)
        reference_gdpa_rms_norm(ref.data(),
                                p.q_residual ? q.data() : nullptr,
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
