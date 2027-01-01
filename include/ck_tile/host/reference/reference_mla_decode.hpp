// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/host_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <thread>
#include <vector>

namespace ck_tile {

// Weight-absorbed MLA attention over a paged latent KV cache.
//
// q:   [total_q, nhead, hdim_kv], hdim_kv = latent rank + rope dims
// kv:  [num_pages, page_size, 1, hdim_kv], one KV head; V is the first hdim_v dims of a row
// o:   [total_q, nhead, hdim_v]
// lse: [total_q, nhead], natural log
//
// Sequence b owns the query rows [qo_indptr[b], qo_indptr[b + 1]) and the logical pages
// kv_indices[kv_indptr[b] .. kv_indptr[b + 1]), the last of which holds kv_last_page_lens[b]
// tokens. With causal, query i of qlen sees the first kv_len - qlen + i + 1 tokens. A query that
// sees none gets o = 0 and lse = -inf.
template <typename QDataType, typename KVDataType, typename ODataType, typename LSEDataType = float>
CK_TILE_HOST void reference_mla_decode(
    const HostTensor<QDataType>& q,
    const HostTensor<KVDataType>& kv,
    const std::vector<int32_t>& qo_indptr,
    const std::vector<int32_t>& kv_indptr,
    const std::vector<int32_t>& kv_indices,
    const std::vector<int32_t>& kv_last_page_lens,
    double sm_scale,
    bool causal,
    HostTensor<ODataType>& o,
    std::optional<std::reference_wrapper<HostTensor<LSEDataType>>> lse = std::nullopt)
{
    const std::size_t nhead     = q.get_length(1);
    const std::size_t hdim_kv   = q.get_length(2);
    const std::size_t hdim_v    = o.get_length(2);
    const int64_t page_size     = static_cast<int64_t>(kv.get_length(1));
    const std::size_t num_batch = qo_indptr.size() - 1;

    // leave half of a shared host to the others
    const std::size_t num_threads =
        std::max<std::size_t>(1, std::thread::hardware_concurrency() / 2);

    for(std::size_t b = 0; b < num_batch; ++b)
    {
        const int64_t num_pages = kv_indptr[b + 1] - kv_indptr[b];
        const int64_t kv_len =
            num_pages == 0 ? 0 : (num_pages - 1) * page_size + kv_last_page_lens[b];
        const int64_t qlen = qo_indptr[b + 1] - qo_indptr[b];
        if(qlen == 0)
            continue;

        auto f = [&](auto i_q, auto h) {
            const std::size_t row = qo_indptr[b] + i_q;
            const int64_t visible =
                causal ? std::max<int64_t>(0, kv_len - qlen + static_cast<int64_t>(i_q) + 1)
                       : kv_len;

            std::vector<float> q_row(hdim_kv);
            for(std::size_t d = 0; d < hdim_kv; ++d)
                q_row[d] = type_convert<float>(q(row, h, d));

            const auto kv_at = [&](int64_t t, std::size_t d) {
                const std::size_t page = kv_indices[kv_indptr[b] + t / page_size];
                return type_convert<float>(kv(page, t % page_size, 0, d));
            };

            std::vector<double> score(visible);
            double s_max = -std::numeric_limits<double>::infinity();
            for(int64_t t = 0; t < visible; ++t)
            {
                double s = 0;
                for(std::size_t d = 0; d < hdim_kv; ++d)
                    s += static_cast<double>(q_row[d]) * kv_at(t, d);
                score[t] = s * sm_scale;
                s_max    = std::max(s_max, score[t]);
            }

            double p_sum = 0;
            std::vector<double> acc(hdim_v, 0);
            for(int64_t t = 0; t < visible; ++t)
            {
                const double p = std::exp(score[t] - s_max);
                p_sum += p;
                for(std::size_t d = 0; d < hdim_v; ++d)
                    acc[d] += p * kv_at(t, d);
            }

            for(std::size_t d = 0; d < hdim_v; ++d)
                o(row, h, d) = type_convert<ODataType>(
                    visible == 0 ? 0.f : static_cast<float>(acc[d] / p_sum));
            if(lse.has_value())
                lse->get()(row, h) = visible == 0
                                         ? -std::numeric_limits<LSEDataType>::infinity()
                                         : static_cast<LSEDataType>(s_max + std::log(p_sum));
        };
        make_ParallelTensorFunctor(f, static_cast<std::size_t>(qlen), nhead)(num_threads);
    }
}

} // namespace ck_tile
