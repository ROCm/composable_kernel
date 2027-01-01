// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/host.hpp"
#include "ck_tile/host/reference/reference_mla_decode.hpp"
#include "mla_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// The host side of one MLA decode call: the inputs, and room for the outputs.
struct mla_decode_problem
{
    using QDataType   = ck_tile::bf16_t;
    using KVDataType  = ck_tile::bf16_t;
    using ODataType   = ck_tile::bf16_t;
    using LSEDataType = float;

    // fp8: the call gets q and kv, which hold values of it times the scales, as fp8.
    mla_data_type data_type = mla_data_type::bf16;
    float q_scale           = 1.f;
    float kv_scale          = 1.f;

    ck_tile::index_t nhead     = 0;
    ck_tile::index_t page_size = 1;
    float sm_scale             = 1.f;
    bool causal                = true;

    std::vector<int32_t> qo_indptr{0};
    std::vector<int32_t> kv_indptr{0};
    std::vector<int32_t> kv_indices;
    std::vector<int32_t> kv_last_page_lens;

    ck_tile::HostTensor<QDataType> q{{0, 0, 0}};
    ck_tile::HostTensor<KVDataType> kv{{0, 0, 0, 0}};

    ck_tile::index_t batch() const { return static_cast<ck_tile::index_t>(qo_indptr.size()) - 1; }
    ck_tile::index_t total_q() const { return qo_indptr.back(); }

    ck_tile::index_t seqlen_q(ck_tile::index_t b) const { return qo_indptr[b + 1] - qo_indptr[b]; }
    ck_tile::index_t seqlen_k(ck_tile::index_t b) const
    {
        const auto pages = kv_indptr[b + 1] - kv_indptr[b];
        return pages == 0 ? 0 : (pages - 1) * page_size + kv_last_page_lens[b];
    }
    ck_tile::index_t max_seqlen_q() const
    {
        ck_tile::index_t n = 0;
        for(ck_tile::index_t b = 0; b < batch(); ++b)
            n = std::max(n, seqlen_q(b));
        return n;
    }
    ck_tile::index_t max_seqlen_k() const
    {
        ck_tile::index_t n = 0;
        for(ck_tile::index_t b = 0; b < batch(); ++b)
            n = std::max(n, seqlen_k(b));
        return n;
    }

    int64_t total_seqlen_k() const
    {
        int64_t n = 0;
        for(ck_tile::index_t b = 0; b < batch(); ++b)
            n += seqlen_k(b);
        return n;
    }

    ck_tile::HostTensor<ODataType> make_o() const
    {
        return ck_tile::HostTensor<ODataType>(
            {total_q(), nhead, static_cast<ck_tile::index_t>(kMlaHdimV)});
    }
    ck_tile::HostTensor<LSEDataType> make_lse() const
    {
        return ck_tile::HostTensor<LSEDataType>({total_q(), nhead});
    }

    void run_reference(ck_tile::HostTensor<ODataType>& o,
                       ck_tile::HostTensor<LSEDataType>& lse) const
    {
        ck_tile::reference_mla_decode<QDataType, KVDataType, ODataType, LSEDataType>(
            q,
            kv,
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_lens,
            static_cast<double>(sm_scale),
            causal,
            o,
            std::ref(lse));
    }
};

// Normal Q and KV. The pages of all sequences are scattered over the cache, and the tokens past
// the end of a sequence are NaN: a kernel that lets them reach its result fails validation.
inline mla_decode_problem make_mla_decode_problem(const std::vector<int32_t>& seqlens_q,
                                                  const std::vector<int32_t>& seqlens_k,
                                                  ck_tile::index_t nhead,
                                                  ck_tile::index_t page_size,
                                                  float sm_scale,
                                                  bool causal,
                                                  uint32_t seed)
{
    if(seqlens_q.size() != seqlens_k.size())
        throw std::invalid_argument("one query and one key length per sequence");

    mla_decode_problem p;
    p.nhead     = nhead;
    p.page_size = page_size;
    p.sm_scale  = sm_scale;
    p.causal    = causal;
    for(std::size_t b = 0; b < seqlens_q.size(); ++b)
    {
        const int32_t pages = ck_tile::integer_divide_ceil(seqlens_k[b], page_size);
        p.qo_indptr.push_back(p.qo_indptr.back() + seqlens_q[b]);
        p.kv_indptr.push_back(p.kv_indptr.back() + pages);
        p.kv_last_page_lens.push_back(pages == 0 ? 0 : seqlens_k[b] - (pages - 1) * page_size);
    }

    const int32_t num_pages = std::max(p.kv_indptr.back(), 1);
    p.kv_indices.resize(p.kv_indptr.back());
    std::iota(p.kv_indices.begin(), p.kv_indices.end(), 0);
    std::mt19937 gen(seed);
    std::shuffle(p.kv_indices.begin(), p.kv_indices.end(), gen);

    p.q  = ck_tile::HostTensor<ck_tile::bf16_t>({p.total_q(), nhead, kMlaHdimQK});
    p.kv = ck_tile::HostTensor<ck_tile::bf16_t>({num_pages, page_size, 1, kMlaHdimQK});
    ck_tile::FillNormalDistribution<ck_tile::bf16_t>{0.f, 1.f, seed + 1}(p.q);
    // Drawing billions of values takes minutes: a large cache repeats its first pages.
    const std::size_t page_elements = static_cast<std::size_t>(page_size) * kMlaHdimQK;
    const std::size_t drawn =
        std::min(p.kv.size(), (std::size_t{1} << 25) / page_elements * page_elements);
    ck_tile::FillNormalDistribution<ck_tile::bf16_t>{0.f, 1.f, seed + 2}(p.kv.begin(),
                                                                         p.kv.begin() + drawn);
    for(std::size_t i = drawn; i < p.kv.size(); ++i)
        p.kv.data()[i] = p.kv.data()[i - drawn];
    for(ck_tile::index_t b = 0; b < p.batch(); ++b)
    {
        if(p.kv_indptr[b] == p.kv_indptr[b + 1])
            continue;
        const int32_t last = p.kv_indices[p.kv_indptr[b + 1] - 1];
        for(int32_t t = p.kv_last_page_lens[b]; t < page_size; ++t)
            for(ck_tile::index_t d = 0; d < kMlaHdimQK; ++d)
                p.kv(last, t, 0, d) = ck_tile::numeric<ck_tile::bf16_t>::quiet_NaN();
    }
    return p;
}

// Rounds Q and the KV to fp8 values times the scales, for a call in fp8.
inline void make_mla_decode_fp8(mla_decode_problem& p, float q_scale, float kv_scale)
{
    p.data_type      = mla_data_type::fp8;
    p.q_scale        = q_scale;
    p.kv_scale       = kv_scale;
    const auto round = [](auto& tensor, float scale) {
        for(auto& x : tensor)
            x = ck_tile::type_convert<ck_tile::bf16_t>(
                scale * ck_tile::type_convert<float>(ck_tile::type_convert<ck_tile::fp8_t>(
                            ck_tile::type_convert<float>(x) / scale)));
    };
    round(p.q, q_scale);
    round(p.kv, kv_scale);
}

inline std::vector<ck_tile::fp8_t> mla_decode_as_fp8(const ck_tile::HostTensor<ck_tile::bf16_t>& t,
                                                     float scale)
{
    std::vector<ck_tile::fp8_t> v(t.size());
    std::transform(t.begin(), t.end(), v.begin(), [&](auto x) {
        return ck_tile::type_convert<ck_tile::fp8_t>(ck_tile::type_convert<float>(x) / scale);
    });
    return v;
}

template <typename T>
void read_mla_decode_file(const std::string& path, T* data, std::size_t count)
{
    std::ifstream f(path, std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(data), count * sizeof(T)))
        throw std::runtime_error("cannot read " + std::to_string(count * sizeof(T)) +
                                 " bytes from " + path);
}

// A call dumped by script/dump_aiter_mla_decode.py: meta.txt with "name value" lines and one raw
// little-endian file per tensor.
inline std::map<std::string, double> read_mla_decode_meta(const std::string& dir)
{
    std::ifstream f(dir + "/meta.txt");
    if(!f)
        throw std::runtime_error("cannot open " + dir + "/meta.txt");
    std::map<std::string, double> meta;
    std::string name;
    double value;
    while(f >> name >> value)
        meta[name] = value;
    return meta;
}

inline mla_decode_problem load_mla_decode_problem(const std::string& dir)
{
    const auto meta = read_mla_decode_meta(dir);
    const auto geti = [&](const char* n) { return static_cast<int32_t>(meta.at(n)); };

    mla_decode_problem p;
    p.nhead     = geti("nhead");
    p.page_size = geti("page_size");
    p.sm_scale  = static_cast<float>(meta.at("sm_scale"));
    p.causal    = geti("causal") != 0;
    p.qo_indptr.resize(geti("batch") + 1);
    p.kv_indptr.resize(geti("batch") + 1);
    p.kv_last_page_lens.resize(geti("batch"));
    p.kv_indices.resize(geti("num_kv_indices"));
    p.q  = ck_tile::HostTensor<ck_tile::bf16_t>({geti("total_q"), p.nhead, kMlaHdimQK});
    p.kv = ck_tile::HostTensor<ck_tile::bf16_t>({geti("num_pages"), p.page_size, 1, kMlaHdimQK});
    read_mla_decode_file(dir + "/qo_indptr.bin", p.qo_indptr.data(), p.qo_indptr.size());
    read_mla_decode_file(dir + "/kv_indptr.bin", p.kv_indptr.data(), p.kv_indptr.size());
    read_mla_decode_file(
        dir + "/kv_last_page_lens.bin", p.kv_last_page_lens.data(), p.kv_last_page_lens.size());
    read_mla_decode_file(dir + "/kv_indices.bin", p.kv_indices.data(), p.kv_indices.size());
    read_mla_decode_file(dir + "/q.bin", p.q.data(), p.q.get_element_space_size());
    read_mla_decode_file(dir + "/kv.bin", p.kv.data(), p.kv.get_element_space_size());
    return p;
}

struct mla_decode_run
{
    float time_ms = -1.f; // negative if not supported
    mla_decode_plan plan{};
    std::string reason;
};

inline mla_decode_run run_mla_decode(const mla_decode_problem& p,
                                     mla_decode_plan forced, // 0: chosen by the library
                                     bool has_lse,
                                     const ck_tile::stream_config& config,
                                     ck_tile::HostTensor<ck_tile::bf16_t>& o,
                                     ck_tile::HostTensor<float>& lse,
                                     // zeroed before its first use; null for one of this run
                                     const ck_tile::DeviceMem* shared_workspace = nullptr)
{
    const auto upload = [](ck_tile::DeviceMem& mem, const auto& host) {
        if(std::size(host) > 0)
            mem.ToDevice(std::data(host), std::size(host) * sizeof(*std::data(host)));
    };
    // DeviceMem rejects a size of 0
    const auto bytes = [](const auto& host) {
        return std::max<std::size_t>(std::size(host) * sizeof(*std::data(host)), 4);
    };
    const bool is_fp8 = p.data_type == mla_data_type::fp8;
    ck_tile::DeviceMem q(is_fp8 ? std::max<std::size_t>(p.q.size(), 4) : bytes(p.q));
    ck_tile::DeviceMem kv(is_fp8 ? p.kv.size() : bytes(p.kv));
    ck_tile::DeviceMem qo_indptr(bytes(p.qo_indptr));
    ck_tile::DeviceMem kv_indptr(bytes(p.kv_indptr));
    ck_tile::DeviceMem kv_indices(bytes(p.kv_indices));
    ck_tile::DeviceMem last_lens(bytes(p.kv_last_page_lens));
    if(is_fp8)
    {
        upload(q, mla_decode_as_fp8(p.q, p.q_scale));
        upload(kv, mla_decode_as_fp8(p.kv, p.kv_scale));
    }
    else
    {
        upload(q, p.q);
        upload(kv, p.kv);
    }
    upload(qo_indptr, p.qo_indptr);
    upload(kv_indptr, p.kv_indptr);
    upload(kv_indices, p.kv_indices);
    upload(last_lens, p.kv_last_page_lens);
    ck_tile::DeviceMem o_dev(o.get_element_space_size_in_bytes());
    ck_tile::DeviceMem lse_dev(lse.get_element_space_size_in_bytes());
    // a row the kernel leaves out keeps NaN
    o_dev.SetValue<uint16_t>(0x7fff);
    lse_dev.SetValue<uint32_t>(0x7fffffff);

    mla_decode_args args{};
    args.q_ptr     = q.GetDeviceBuffer();
    args.kv_ptr    = kv.GetDeviceBuffer();
    args.o_ptr     = o_dev.GetDeviceBuffer();
    args.lse_ptr   = has_lse ? lse_dev.GetDeviceBuffer() : nullptr;
    args.qo_indptr = static_cast<const int32_t*>(qo_indptr.GetDeviceBuffer());
    args.kv_indptr = static_cast<const int32_t*>(kv_indptr.GetDeviceBuffer());
    // a table without entries has no address
    args.kv_indices =
        p.kv_indices.empty() ? nullptr : static_cast<const int32_t*>(kv_indices.GetDeviceBuffer());
    args.kv_last_page_lens = static_cast<const int32_t*>(last_lens.GetDeviceBuffer());
    args.batch             = p.batch();
    args.total_q           = p.total_q();
    args.nhead             = p.nhead;
    args.max_seqlen_q      = p.max_seqlen_q();
    args.page_size         = p.page_size;
    args.num_kv_indices    = static_cast<ck_tile::index_t>(p.kv_indices.size());
    args.max_seqlen_k      = p.max_seqlen_k();
    args.num_kv_splits     = forced.num_splits;
    args.rows_per_tile     = forced.rows_per_tile;
    args.sm_scale          = p.sm_scale;
    args.q_scale           = p.q_scale;
    args.kv_scale          = p.kv_scale;
    args.data_type         = p.data_type;
    args.causal            = p.causal;

    const auto limits = mla_decode_get_limits();
    mla_decode_run r;
    r.plan = mla_decode_get_plan(args, limits);

    const std::size_t workspace_bytes = mla_decode_get_workspace_size(args, limits);
    ck_tile::DeviceMem own_workspace;
    if(shared_workspace == nullptr && workspace_bytes > 0)
    {
        own_workspace.Realloc(workspace_bytes);
        own_workspace.SetZero();
        args.workspace_ptr = own_workspace.GetDeviceBuffer();
    }
    else if(shared_workspace != nullptr)
    {
        if(shared_workspace->GetBufferSize() < workspace_bytes)
            throw std::invalid_argument("the shared workspace is too small");
        args.workspace_ptr = shared_workspace->GetDeviceBuffer();
    }

    r.reason = mla_decode_unsupported_reason(args);
    if(!r.reason.empty())
        return r;
    r.time_ms = mla_decode(args, config);
    o_dev.FromDevice(o.data());
    if(has_lse)
        lse_dev.FromDevice(lse.data());
    return r;
}

// rtol is the most a bf16 ulp is of a value, 2^-7. atol is for the values of O that are small
// because the tokens they average cancel out: their error is one of the tokens' P.
inline bool check_mla_decode(const ck_tile::HostTensor<ck_tile::bf16_t>& o,
                             const ck_tile::HostTensor<float>& lse,
                             bool has_lse,
                             const ck_tile::HostTensor<ck_tile::bf16_t>& o_ref,
                             const ck_tile::HostTensor<float>& lse_ref,
                             mla_data_type data_type = mla_data_type::bf16)
{
    bool pass = true;
    if(data_type == mla_data_type::fp8)
    {
        // P has 4 significant bits, which shows where few tokens have most of the weight: any
        // element may be off by that much of a token's value, but not many.
        pass = ck_tile::check_err(o, o_ref, "Error: O differs from the reference", 6e-2, 0.2);
        double error = 0, value = 0;
        for(std::size_t i = 0; i < o_ref.size(); ++i)
        {
            const double r = ck_tile::type_convert<float>(o_ref.data()[i]);
            const double d = ck_tile::type_convert<float>(o.data()[i]) - r;
            error += d * d;
            value += r * r;
        }
        if(!(error <= 0.05 * 0.05 * value))
        {
            std::cerr << "Error: O differs from the reference by " << std::sqrt(error / value)
                      << " of its norm" << std::endl;
            pass = false;
        }
    }
    else
        pass = ck_tile::check_err(o, o_ref, "Error: O differs from the reference", 8e-3, 4e-3);
    if(!has_lse)
        return pass;
    // check_err takes no infinities
    for(std::size_t i = 0; i < lse_ref.get_element_space_size(); ++i)
    {
        const float x       = lse.data()[i];
        const float r       = lse_ref.data()[i];
        const bool same_inf = std::isinf(x) && std::isinf(r) && std::signbit(x) == std::signbit(r);
        if(same_inf || std::abs(x - r) <= 2e-3f + 2e-3f * std::abs(r))
            continue;
        std::cerr << "Error: LSE differs from the reference: [" << i << "] " << x << " != " << r
                  << std::endl;
        return false;
    }
    return pass;
}
