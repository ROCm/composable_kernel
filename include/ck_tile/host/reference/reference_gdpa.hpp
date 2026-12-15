// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/block/block_attention_activation_enum.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace ck_tile {

// gelu with the tanh approximation, what the kernels' FAST_GELU computes
inline float reference_gdpa_fast_gelu(float x)
{
    constexpr float c0 = 0.7978845608028654f; // sqrt(2 / pi)
    return 0.5f * x * (1.f + std::tanh(c0 * (x + 0.044715f * x * x * x)));
}

// The activations by AttentionActivationId (the activations a GDPA pipeline takes at run time);
// head_activations: one a query head (empty: `activation` for every head).
inline float reference_gdpa_activation(float x, int32_t id)
{
    using Id = ck_tile::AttentionActivationId;
    switch(static_cast<Id>(id))
    {
    case Id::GELU: return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f));
    case Id::GELU_APPROX:
    case Id::FAST_GELU: return reference_gdpa_fast_gelu(x);
    case Id::FAST_GELU_BF16:
        return 0.5f * x * (1.f + std::tanh(0.796875f * (x + 0.044715f * x * x * x)));
    case Id::LEAKY_RELU: return x >= 0.f ? x : 0.01f * x;
    case Id::RELU: return std::max(x, 0.f);
    case Id::SILU:
    case Id::FAST_SILU: return x / (1.f + std::exp(-x));
    case Id::HARDSWISH: return x * std::min(std::max(x + 3.f, 0.f), 6.f) / 6.f;
    case Id::RELU_SQUARE: return std::max(x, 0.f) * std::max(x, 0.f);
    case Id::RAW:
    default: return x;
    }
}

// LayerNorm of each row of x [rows, n] over its n values, with weight and bias [n] (null: 1 and
// 0), rounded to DataType: the fused layer norm's Q'.
template <typename DataType>
std::vector<DataType> reference_gdpa_layernorm(const DataType* x,
                                               size_t rows,
                                               int n,
                                               float eps,
                                               const DataType* weight = nullptr,
                                               const DataType* bias   = nullptr)
{
    std::vector<DataType> y(rows * n);
    for(size_t r = 0; r < rows; ++r)
    {
        double sum = 0, sum_sq = 0;
        for(int i = 0; i < n; ++i)
        {
            const double e = ck_tile::type_convert<float>(x[r * n + i]);
            sum += e;
            sum_sq += e * e;
        }
        const double mean = sum / n;
        const double rstd = 1.0 / std::sqrt(sum_sq / n - mean * mean + eps);
        for(int i = 0; i < n; ++i)
        {
            const double w = weight ? ck_tile::type_convert<float>(weight[i]) : 1.0;
            const double b = bias ? ck_tile::type_convert<float>(bias[i]) : 0.0;
            y[r * n + i]   = ck_tile::type_convert<DataType>(static_cast<float>(
                (ck_tile::type_convert<float>(x[r * n + i]) - mean) * rstd * w + b));
        }
    }
    return y;
}

// The fused epilogue on o [rows, n] (fp32): o += q_residual (when not null), the RMS norm of
// each row over its n values with weight [n] (null: 1), then post_residual added (in fp32:
// the result is rounded once, by the caller).
template <typename DataType>
void reference_gdpa_rms_norm(float* o,
                             const DataType* q_residual,
                             size_t rows,
                             int n,
                             float eps,
                             const DataType* weight        = nullptr,
                             const DataType* post_residual = nullptr)
{
    for(size_t r = 0; r < rows; ++r)
    {
        double sum_sq = 0;
        for(int i = 0; i < n; ++i)
        {
            if(q_residual != nullptr)
                o[r * n + i] += ck_tile::type_convert<float>(q_residual[r * n + i]);
            sum_sq += static_cast<double>(o[r * n + i]) * o[r * n + i];
        }
        const double rrms = 1.0 / std::sqrt(sum_sq / n + eps);
        for(int i = 0; i < n; ++i)
        {
            const double w = weight ? ck_tile::type_convert<float>(weight[i]) : 1.0;
            o[r * n + i]   = static_cast<float>(o[r * n + i] * rrms * w);
            if(post_residual != nullptr)
                o[r * n + i] += ck_tile::type_convert<float>(post_residual[r * n + i]);
        }
    }
}

// O = (act(scale * Q K^T) * out_scale) V per batch and head, on the host, in fp32, a query
// taking the keys of its window that `kept` keeps (gdpa_fwd_args' masks): P rounded to the input
// type before P V, as the kernels round it. Q [rows_q, nhead_q, hdim_q], K [rows_k, nhead_k,
// hdim_q], V [rows_k, nhead_k, hdim_v] and O [rows_q, nhead_q, hdim_v] are row-major, batch b's
// rows [seqstart_q[b], seqstart_q[b + 1]) of Q and O and [seqstart_k[b], seqstart_k[b + 1]) of
// K and V (batch mode: equal lengths, rows of one batch after another). The query heads share
// a key head nhead_q / nhead_k at a time (GQA).
template <typename DataType>
void reference_gdpa(const DataType* q,
                    const DataType* k,
                    const DataType* v,
                    float* o,
                    const std::vector<int32_t>& seqstart_q,
                    const std::vector<int32_t>& seqstart_k,
                    int nhead_q,
                    int nhead_k,
                    int hdim_q,
                    int hdim_v,
                    float scale,
                    int32_t activation                             = 3,
                    const std::vector<int32_t>& head_activations   = {},
                    float out_scale                                = 1.f,
                    int window_left                                = -1,
                    int window_right                               = -1,
                    bool window_bottom_right                       = false,
                    const std::function<bool(int, int, int)>& kept = {})
{
    const int batch = static_cast<int>(seqstart_q.size()) - 1;
    const int ratio = nhead_q / nhead_k;
    auto to_float   = [](DataType x) { return ck_tile::type_convert<float>(x); };

    // one (batch, head) at a time on each thread
    auto run = [&](int item) {
        const int b = item / nhead_q, h = item % nhead_q, hk = h / ratio;
        const int32_t act = head_activations.empty() ? activation : head_activations[h];
        const int q0 = seqstart_q[b], sq = seqstart_q[b + 1] - q0;
        const int k0 = seqstart_k[b], sk = seqstart_k[b + 1] - k0;
        std::vector<float> kf(static_cast<size_t>(sk) * hdim_q);
        std::vector<float> vf(static_cast<size_t>(sk) * hdim_v);
        for(int j = 0; j < sk; ++j)
        {
            const size_t row = static_cast<size_t>(k0 + j) * nhead_k + hk;
            for(int d = 0; d < hdim_q; ++d)
                kf[j * hdim_q + d] = to_float(k[row * hdim_q + d]);
            for(int d = 0; d < hdim_v; ++d)
                vf[j * hdim_v + d] = to_float(v[row * hdim_v + d]);
        }
        std::vector<float> qf(hdim_q), acc(hdim_v);
        for(int i = 0; i < sq; ++i)
        {
            const size_t row = static_cast<size_t>(q0 + i) * nhead_q + h;
            for(int d = 0; d < hdim_q; ++d)
                qf[d] = to_float(q[row * hdim_q + d]);
            std::fill(acc.begin(), acc.end(), 0.f);
            for(int j = 0; j < sk; ++j)
            {
                // (the mask: key j out of query i's window)
                const int off = j - (i + (window_bottom_right ? sk - sq : 0));
                if((window_left >= 0 && off < -window_left) ||
                   (window_right >= 0 && off > window_right))
                    continue;
                // (... or a pair the caller's mask leaves out: kept(batch, query, key))
                if(kept && !kept(b, i, j))
                    continue;
                float s = 0.f;
                for(int d = 0; d < hdim_q; ++d)
                    s += qf[d] * kf[j * hdim_q + d];
                const float p = to_float(ck_tile::type_convert<DataType>(
                    reference_gdpa_activation(scale * s, act) * out_scale));
                for(int d = 0; d < hdim_v; ++d)
                    acc[d] += p * vf[j * hdim_v + d];
            }
            std::copy(acc.begin(), acc.end(), o + row * hdim_v);
        }
    };

    const int num_items = batch * nhead_q;
    const int num_threads =
        std::max(1, std::min<int>(std::thread::hardware_concurrency(), num_items));
    std::vector<std::thread> threads;
    for(int t = 0; t < num_threads; ++t)
        threads.emplace_back([&, t] {
            for(int item = t; item < num_items; item += num_threads)
                run(item);
        });
    for(auto& t : threads)
        t.join();
}

} // namespace ck_tile
