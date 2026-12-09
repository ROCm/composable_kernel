// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/host.hpp"
#include "ck_tile/ref/naive_attention.hpp"
#include "fmha_fwd.hpp"
#include "fmha_fwd_head_grouping.hpp"
#include "utils.hpp"
#include "ck_tile/utility/json_dump.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <cmath>
#include <numeric>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if CK_TILE_FMHA_FWD_APPENDKV_API && !CK_TILE_FMHA_FWD_SPLITKV_API
#error "we should enable fmha_fwd_splitkv() api in order to cooperate with fmha_fwd_appendkv()"
#endif

#if __clang_major__ >= 23
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wlifetime-safety-invalidation"
#endif
enum class fwd_result
{
    success,
    failure,
    invalid_args,
    no_instance,
};

// different threshold for different dtype
template <typename DataTypeConfig>
auto get_elimit(std::string /*init_method*/)
{
    double rtol = 1e-3;
    double atol = 1e-3;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaFwdFp32>(std::string /*init_method*/)
{
    double rtol = 1e-5;
    double atol = 1e-5;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaFwdBf16>(std::string /*init_method*/)
{
    double rtol = 1e-2;
    double atol = 1e-2;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaFwdFp8Bf16>(std::string /*init_method*/)
{
    double rtol = 1e-2;
    double atol = 1.8e-1;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaFwdFp8>(std::string /*init_method*/)
{
    double rtol = 1e-2;
    double atol = 1.8e-1;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaFwdMxFp8>(std::string /*init_method*/)
{
    double rtol = 1e-2;
    double atol = 1.8e-1;
    return ck_tile::make_tuple(rtol, atol);
}

template <>
auto get_elimit<FmhaFwdMxFp8Bf16>(std::string init_method)
{
    return get_elimit<FmhaFwdMxFp8>(init_method);
}

template <>
auto get_elimit<FmhaFwdMxFp4>(std::string /*init_method*/)
{
    double rtol = 1e-1;
    double atol = 2.6e-1;
    return ck_tile::make_tuple(rtol, atol);
}

int num_splits_heuristic(int batch_nhead_mblocks,
                         int num_SMs,
                         int max_splits,
                         float fill_threshold = 0.8f)
{
    // If we have enough to almost fill the SMs, then just use 1 split
    if(batch_nhead_mblocks >= fill_threshold * num_SMs)
    {
        return 1;
    }
    max_splits           = std::min({max_splits, num_SMs});
    float max_efficiency = 0.f;
    std::vector<float> efficiency;
    efficiency.reserve(max_splits);
    for(int num_splits = 1; num_splits <= max_splits; num_splits++)
    {
        float n_waves = float(batch_nhead_mblocks * num_splits) / num_SMs;
        float eff     = n_waves / ceil(n_waves);
        // printf("num_splits = %d, eff = %f\n", num_splits, eff);
        if(eff > max_efficiency)
        {
            max_efficiency = eff;
        }
        efficiency.push_back(eff);
    }
    for(int num_splits = 1; num_splits <= max_splits; num_splits++)
    {
        if(efficiency[num_splits - 1] >= 0.85 * max_efficiency)
        {
            // printf("num_splits chosen = %d\n", num_splits);
            return num_splits;
        }
    }
    return 1;
}

int override_num_splits_if_necessary(int batch,
                                     int nhead,
                                     int nhead_k,
                                     int max_seqlen_q,
                                     int max_seqlen_k,
                                     [[maybe_unused]] int hdim_q,
                                     [[maybe_unused]] int hdim_v,
                                     float p_drop,
                                     int num_splits,
                                     [[maybe_unused]] int kv_elem_bytes = 2,
                                     bool merge_heads                   = false)
{
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
    {
        return num_splits;
    }

    hipDeviceProp_t props{};
    status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
    {
        return num_splits;
    }

    // tile size should match the generate.py
    const int kM0 = 64;

    // merge_heads: the split kernel folds a KV head's single-query heads into one tile's rows
    // (the caller knows which instance takes the call), launching nhead_k heads of ratio rows
    const int ratio        = nhead / std::max(nhead_k, 1);
    const int rows         = merge_heads ? ratio : max_seqlen_q;
    const int heads        = merge_heads ? std::max(nhead_k, 1) : nhead;
    const int num_m_blocks = ck_tile::integer_divide_ceil(rows, kM0);

    if(num_splits < 1 && p_drop == 0.0f)
    {
        // props.multiProcessorCount for >=gfx10 is the number of WGPs (each has 2 CUs)
        const int num_blocks_per_SM = props.warpSize == 32 ? 4 : 2;

        // The split cap and fill threshold below are tuned for gfx125 only; the
        // cap also assumes its bn0 64 split-kv tile (gfx9/gfx12 also emit bn0 128).
        const bool is_gfx125 = std::string{props.gcnArchName}.compare(0, 6, "gfx125") == 0;

        int max_splits       = 128;
        float fill_threshold = 0.8f;
        if(is_gfx125)
        {
            // qr_tdm_pingpong's decode tile (16 query rows; GQA folds a KV head's query heads
            // into them): split a grid of fewer workgroups than WGPs to about 2 of them a WGP,
            // each split reading at least 256 KiB of K and V (whatever the input type: 512
            // keys at bf16 d128, 1024 at fp8 / MX), at most 32 splits (the combine's cost grows
            // with them). gfx1250 d128 32/8 heads, batch 1..8 x 4k..128k keys, end to end (main
            // + combine), geomean of the best split count (worst): bf16 0.992 (0.947), fp8
            // 0.987 (0.927), MX 0.984 (0.929).
            // qr_tdm's split-kv instances (the fallback of what pingpong refuses) and the fp8 /
            // MX pingpong ones need whole 8-element head dims: keep other head dims whole.
            if(hdim_q % 8 != 0 || hdim_v % 8 != 0)
                return 1;
            // The workgroups the split kernel launches a split: up to 16 rows (32 at fp8 / MX
            // up to d64, as the split-KV dispatch) take the 16-row tile, more the 64-row one.
            const int decode_rows = kv_elem_bytes == 1 && hdim_q <= 64 ? 32 : 16;
            const int tile        = rows <= decode_rows ? 16 : 64;
            const int blocks      = batch * heads * ck_tile::integer_divide_ceil(rows, tile);
            const int wgps        = props.multiProcessorCount;
            // (no workgroups: an empty query, nothing to split)
            if(blocks <= 0 || blocks >= wgps)
                return 1;
            const int by_grid   = ck_tile::integer_divide_ceil(2 * wgps, blocks);
            const int key_bytes = std::max(1, (hdim_q + hdim_v) * kv_elem_bytes);
            const int min_keys  = ck_tile::integer_divide_ceil(256 * 1024, key_bytes);
            const int by_keys   = std::max(1, max_seqlen_k / min_keys);
            return std::min({by_grid, by_keys, 32});
        }

        return num_splits_heuristic(batch * heads * num_m_blocks,
                                    props.multiProcessorCount * num_blocks_per_SM,
                                    max_splits,
                                    fill_threshold);
    }

    return num_splits;
}

// (the MHA form: every query head its own KV head)
inline int override_num_splits_if_necessary(int batch,
                                            int nhead,
                                            int max_seqlen_q,
                                            int max_seqlen_k,
                                            int hdim_q,
                                            int hdim_v,
                                            float p_drop,
                                            int num_splits)
{
    return override_num_splits_if_necessary(
        batch, nhead, nhead, max_seqlen_q, max_seqlen_k, hdim_q, hdim_v, p_drop, num_splits);
}

template <typename SMPLComputeDataType>
void copy_attention_scores_with_sink(const ck_tile::HostTensor<SMPLComputeDataType>& s_host_ref,
                                     const ck_tile::HostTensor<SMPLComputeDataType>& sink_host,
                                     ck_tile::HostTensor<SMPLComputeDataType>& s_with_sinks_ref,
                                     ck_tile::index_t nhead,
                                     ck_tile::index_t real_seqlen_q,
                                     ck_tile::index_t real_seqlen_k)
{
    for(auto i_h = 0; i_h < nhead; i_h++)
    {
        for(auto i_r = 0; i_r < real_seqlen_q; i_r++)
        {
            for(auto i_c = 0; i_c < real_seqlen_k; i_c++)
            {
                s_with_sinks_ref(i_h, i_r, i_c) = s_host_ref(i_h, i_r, i_c);
            }
            // Append sink token at the end of each row
            s_with_sinks_ref(i_h, i_r, real_seqlen_k) = sink_host(i_h);
        }
    }
}

template <typename TypeConfig, bool IsMx>
struct ScalesConfig
{
    using QScaleDataType = float;
    using KScaleDataType = float;
    using VScaleDataType = float;

    static constexpr ck_tile::index_t kQKScaleGranularity = 1;
    static constexpr ck_tile::index_t kVScaleGranularity  = 1;
};

template <typename TypeConfig>
struct ScalesConfig<TypeConfig, true>
{
    using QScaleDataType = typename TypeConfig::QScaleDataType;
    using KScaleDataType = typename TypeConfig::KScaleDataType;
    using VScaleDataType = typename TypeConfig::VScaleDataType;

    static constexpr ck_tile::index_t kQKScaleGranularity = TypeConfig::kQKScaleGranularity;
    static constexpr ck_tile::index_t kVScaleGranularity  = TypeConfig::kVScaleGranularity;
};

// Pack-GQA (the host-side fold) follows the kernel's own head merge: no fold of a short
// query past qr_tdm_pingpong's 16-row tile on a small grid
// (fmha_fwd_pack_gqa_costs_parallelism), wherever that tile serves the call's traits.
inline bool pack_gqa_costs_parallelism(const fmha_fwd_traits& traits,
                                       ck_tile::index_t batch,
                                       ck_tile::index_t nhead,
                                       ck_tile::index_t nhead_ratio,
                                       ck_tile::index_t seqlen_q)
{
    return fmha_fwd_pack_gqa_costs_parallelism(
               batch, nhead, nhead_ratio, seqlen_q, ck_tile::get_num_cus()) &&
           fmha_fwd_has_short_query_tile(traits);
}

template <typename DataTypeConfig>
fwd_result fmha_fwd_run(mode_enum mode,
                        ck_tile::index_t batch,
                        ck_tile::index_t nhead,
                        ck_tile::index_t nhead_k,
                        std::vector<ck_tile::index_t> seqlen_qs,
                        std::vector<ck_tile::index_t> seqlen_ks,
                        ck_tile::index_t hdim_q,
                        ck_tile::index_t hdim_v,
                        ck_tile::index_t seqlen_knew,
                        std::vector<ck_tile::index_t> seqlen_qpads,
                        std::vector<ck_tile::index_t> seqlen_kpads,
                        std::vector<ck_tile::index_t> q_eff_lens_per_batch,
                        std::vector<ck_tile::index_t> kv_eff_lens_per_batch,
                        ck_tile::index_t rotary_dim,
                        bool i_perm,
                        bool o_perm,
                        float scale_s,
                        float logits_soft_cap,
                        bool is_v_rowmajor,
                        bool lse,
                        ck_tile::index_t page_block_size,
                        bool use_cache_batch_idx,
                        std::string bias_str,
                        float p_drop,
                        uint64_t drop_seed,
                        uint64_t drop_offset,
                        bool drop_prefs,
                        std::string mask_str,
                        std::string qscale_str,
                        bool is_rotary_interleaved,
                        ck_tile::index_t num_splits,
                        std::string init_method,
                        uint32_t seed,
                        int do_validation,
                        int init_sink_value,
                        int pack_gqa,
                        const ck_tile::stream_config& stream_config,
                        std::optional<std::string> json   = std::nullopt,
                        std::string* selected_kernel_name = nullptr,
                        bool store_max_logits             = false,
                        bool kv_shared                    = false,
                        ck_tile::index_t block_scale_q    = 0,
                        ck_tile::index_t block_scale_kv   = 0)
{
    using TypeConfig = FmhaFwdTypeConfig<DataTypeConfig>;

    if(selected_kernel_name != nullptr)
        selected_kernel_name->clear();

    constexpr bool is_mx =
        ck_tile::is_any_of<DataTypeConfig, FmhaFwdMxFp8, FmhaFwdMxFp8Bf16, FmhaFwdMxFp4>::value;

    using QDataType             = typename TypeConfig::QDataType;
    using KDataType             = typename TypeConfig::KDataType;
    using VDataType             = typename TypeConfig::VDataType;
    using BiasDataType          = typename TypeConfig::BiasDataType;
    using RandValOutputDataType = typename TypeConfig::RandValOutputDataType;
    using LSEDataType           = typename TypeConfig::LSEDataType;
    using SaccDataType          = typename TypeConfig::SaccDataType;
    using SMPLComputeDataType   = typename TypeConfig::SMPLComputeDataType;
    using PDataType             = std::conditional_t<is_mx, float, typename TypeConfig::PDataType>;
    using OaccDataType          = typename TypeConfig::OaccDataType;
    using ODataType             = typename TypeConfig::ODataType;

    using QScaleDataType = typename ScalesConfig<TypeConfig, is_mx>::QScaleDataType;
    using KScaleDataType = typename ScalesConfig<TypeConfig, is_mx>::KScaleDataType;
    using VScaleDataType = typename ScalesConfig<TypeConfig, is_mx>::VScaleDataType;

    constexpr ck_tile::index_t kQKScaleGranularity =
        ScalesConfig<TypeConfig, is_mx>::kQKScaleGranularity;
    constexpr ck_tile::index_t kVScaleGranularity =
        ScalesConfig<TypeConfig, is_mx>::kVScaleGranularity;

    // Note: block_scale_size_q_ and block_scale_size_kv_ should be greater than or equal to the
    // compute block size
    // (block_scale_q / block_scale_kv, when positive, override both)
    const ck_tile::index_t block_scale_size_q_ = block_scale_q > 0 ? block_scale_q : 128;

    const std::string data_type = []() {
        if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdFp32>)
            return "fp32";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdFp16>)
            return "fp16";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdBf16>)
            return "bf16";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdFp8>)
            return "fp8";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdBf8>)
            return "bf8";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>)
            return "fp8bf16";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdMxFp8>)
            return "mxfp8";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdMxFp8Bf16>)
            return "mxfp8bf16";
        else if constexpr(std::is_same_v<DataTypeConfig, FmhaFwdMxFp4>)
            return "mxfp4";
        else
            static_assert(false);
    }();

    if(nhead_k < 0)
        nhead_k = nhead;
    if(nhead % nhead_k != 0)
    {
        std::cerr << "nhead:" << nhead << " must be multiple of nhead_k:" << nhead_k << std::endl;
        return fwd_result::invalid_args;
    }

    if(hdim_q % ck_tile::numeric_traits<QDataType>::PackedSize != 0)
    {
        std::cerr << "hdim_q is made even for fp4 Q data type" << std::endl;
        hdim_q =
            ck_tile::integer_least_multiple(hdim_q, ck_tile::numeric_traits<QDataType>::PackedSize);
    }
    if(hdim_q % ck_tile::numeric_traits<KDataType>::PackedSize != 0)
    {
        std::cerr << "hdim_q is made even for fp4 K data type" << std::endl;
        hdim_q =
            ck_tile::integer_least_multiple(hdim_q, ck_tile::numeric_traits<KDataType>::PackedSize);
    }
    if(is_mx && !seqlen_kpads.empty() && seqlen_kpads[0] > 0)
    {
        std::cerr
            << "seqlen_kpads is not supported with MX types. ignoring the 'seqlen_kpads' option"
            << std::endl;
        seqlen_kpads = {-1};
    }

    std::mt19937 random_engine(seed != 0 ? seed : std::random_device{}());
    auto next_seed = [&random_engine]() { return static_cast<unsigned int>(random_engine()); };

    if(hdim_v < 0)
        hdim_v = hdim_q;

#if !CK_TILE_FMHA_FWD_APPENDKV_API
    if(seqlen_knew != 0)
    {
        std::cerr << "fmha_fwd_appendkv() is not enabled. ignoring the 's_knew' option"
                  << std::endl;
        seqlen_knew = 0;
    }
#endif
    if(seqlen_knew < 0)
    {
        seqlen_knew = randint<ck_tile::index_t>(1, seqlen_qs[0], random_engine);
    }

    if constexpr(!(std::is_same_v<DataTypeConfig, FmhaFwdFp16> ||
                   std::is_same_v<DataTypeConfig, FmhaFwdBf16>))
    {
        if(0 < rotary_dim)
        {
            std::cerr << "rotary embedding is only available for data type=fp16|bf16" << std::endl;
            return fwd_result::invalid_args;
        }
    }
#if !CK_TILE_FMHA_FWD_APPENDKV_API
    else if(0 < rotary_dim)
    {
        std::cerr << "rotary embedding is not supported. ignoring the 'rotary_dim' option"
                  << std::endl;
        rotary_dim = 0;
    }
#endif
    // to use fmha_fwd_appendkv(), make sure it's in batch mode
    const bool need_append_kvcache = (0 < seqlen_knew || 0 < rotary_dim);
    if(need_append_kvcache && mode == mode_enum::group)
    {
        std::cerr << "fmha_fwd_appendkv() will be invoked. ignoring the 'mode' option" << std::endl;
        mode = mode_enum::batch;
    }
    if(!(rotary_dim <= hdim_q))
    {
        std::cerr << "rotary_dim should be less than or equal to head dim for q" << std::endl;
        return fwd_result::invalid_args;
    }
    else if(!(rotary_dim % 16 == 0))
    {
        std::cerr << "only rotary dimensions divisible by 16 are currently supported" << std::endl;
        return fwd_result::invalid_args;
    }

#if(!(CK_TILE_FMHA_FWD_APPENDKV_API || CK_TILE_FMHA_FWD_SPLITKV_API || \
      CK_TILE_FMHA_FWD_PAGEDKV_API || CK_TILE_FMHA_FWD_BATCH_PREFILL_API))
    if(0 < page_block_size)
    {
        std::cerr << "paged-kvcache is not supported. ignoring the 'page_block_size' option"
                  << std::endl;
        page_block_size = 0;
    }
#endif

#if !(CK_TILE_FMHA_FWD_APPENDKV_API || CK_TILE_FMHA_FWD_SPLITKV_API || CK_TILE_FMHA_FWD_PAGEDKV_API)
    if(use_cache_batch_idx)
    {
        std::cerr << "split-kv is not supported. ignoring the 'cache_batch_idx' option"
                  << std::endl;
        use_cache_batch_idx = false;
    }
#else
    if(use_cache_batch_idx)
    {
        if(0 < page_block_size)
        {
            std::cerr << "paged-kvcache does not support cache_batch_idx. ignoring the "
                         "'cache_batch_idx' option"
                      << std::endl;
            use_cache_batch_idx = false;
        }
        else if(mode == mode_enum::group)
        {
            std::cerr << "group mode will not use cache_batch_idx. ignoring the "
                         "'cache_batch_idx' option"
                      << std::endl;
            use_cache_batch_idx = false;
        }
    }
#endif
    const bool use_kvcache = (need_append_kvcache || use_cache_batch_idx || 0 < page_block_size);

    // Reject unsupported padding usage in special pipelines (appendkv / splitkv / pagedkv)
    const bool has_group_q_padding =
        mode == mode_enum::group && (!seqlen_qpads.empty() && seqlen_qpads[0] > 0);
    const bool has_group_k_padding =
        mode == mode_enum::group && (!seqlen_kpads.empty() && seqlen_kpads[0] > 0);
    const bool has_group_padding   = has_group_q_padding || has_group_k_padding;
    const bool has_batch_q_padding = mode == mode_enum::batch && !q_eff_lens_per_batch.empty();
    const bool has_batch_k_padding = mode == mode_enum::batch && !kv_eff_lens_per_batch.empty();
    const bool has_batch_padding   = has_batch_q_padding || has_batch_k_padding;
    const bool using_appendkv      = (0 < seqlen_knew || 0 < rotary_dim);
    const bool using_pagedkv       = (0 < page_block_size);
    const bool using_splitkv       = (num_splits > 1) || use_cache_batch_idx;
    if((using_appendkv || using_pagedkv || using_splitkv) &&
       (has_group_padding || has_batch_padding))
    {
        std::cerr << "Padding (physical or effective lengths) is not supported with "
                     "appendkv/splitkv/pagedkv pipelines"
                  << std::endl;
        return fwd_result::invalid_args;
    }
    if(store_max_logits &&
       (!lse || using_appendkv || using_pagedkv || using_splitkv || num_splits < 1))
    {
        std::cerr << "max logits are only stored by fmha_fwd() (no appendkv/pagedkv/splitkv, "
                     "num_splits >= 1), together with the lse (-lse=1)"
                  << std::endl;
        return fwd_result::invalid_args;
    }

    std::tie(seqlen_qs, seqlen_ks, seqlen_qpads, seqlen_kpads) =
        generate_missing_seqlens(mode,
                                 batch,
                                 seqlen_qs,
                                 seqlen_ks,
                                 seqlen_qpads,
                                 seqlen_kpads,
                                 /*seqlen_k_min=*/0 < seqlen_knew ? seqlen_knew : 0,
                                 need_append_kvcache,
                                 random_engine);

    if(ck_tile::numeric_traits<VDataType>::PackedSize != 0)
    {
        // Ensure that all seqlens are even if V has packed data type
        for(auto& s : seqlen_ks)
        {
            s = ck_tile::integer_least_multiple(s, ck_tile::numeric_traits<VDataType>::PackedSize);
        }
        for(auto& s : kv_eff_lens_per_batch)
        {
            s = ck_tile::integer_least_multiple(s, ck_tile::numeric_traits<VDataType>::PackedSize);
        }
    }

    for(ck_tile::index_t wb = 0; wb < batch; ++wb)
    {
        if(seqlen_kpads[wb] > 0 && seqlen_kpads[wb] < seqlen_ks[wb])
        {
            std::cerr << "kpad must be greater than or equal to seqlen for k" << std::endl;
            return fwd_result::invalid_args;
        }
        if(seqlen_qpads[wb] > 0 && seqlen_qpads[wb] < seqlen_qs[wb])
        {
            std::cerr << "qpad must be greater than or equal to seqlen for q" << std::endl;
            return fwd_result::invalid_args;
        }
    }

    // compute kvcache seqlen_k (before appending knew/vnew)
    auto cache_seqlen_ks = seqlen_ks;
    std::transform(cache_seqlen_ks.begin(),
                   cache_seqlen_ks.end(),
                   cache_seqlen_ks.begin(),
                   [&](auto seqlen_k) { return seqlen_k - seqlen_knew; });

#if 0
    std::cout << "seqlen_qs: " << seqlen_qs << std::endl;
    std::cout << "seqlen_ks: " << seqlen_ks << std::endl;
    std::cout << "seqlen_qpads: " << seqlen_qpads << std::endl;
    std::cout << "seqlen_kpads: " << seqlen_kpads << std::endl;
    std::cout << "cache_seqlen_ks: " << cache_seqlen_ks << std::endl;
#endif

    if(scale_s == .0f)
        scale_s = 1.0 / ck_tile::sqrt(static_cast<float>(hdim_q)); // TODO: q ? v ?

    bias_info bias = bias_info::decode(bias_str);

    mask_info mask =
        mask_info::decode(mask_str, seqlen_qs[0], seqlen_ks[0]); // TODO: we don't need x/y anymore

    quant_scale_info qscale = quant_scale_info::decode(qscale_str);

    if(is_mx && qscale.type != quant_scale_enum::mx)
    {
        std::cerr << "The value of qscale_str must be 'mx' for MX data types" << std::endl;
        return fwd_result::invalid_args;
    }
    else if(!is_mx && qscale.type == quant_scale_enum::mx)
    {
        std::cerr << "The value of qscale_str cannot be 'mx' for non-MX data types" << std::endl;
        return fwd_result::invalid_args;
    }
    // Row-major MXFP8 V is served by gfx1250 qr_tdm_fp8_sched; packed MXFP4 V stays col-major.
    if(is_mx && is_v_rowmajor && std::is_same_v<DataTypeConfig, FmhaFwdMxFp4>)
    {
        std::cerr << "The value of is_v_rowmajor must be 'false' for MXFP4" << std::endl;
        return fwd_result::invalid_args;
    }
    if(is_mx && is_v_rowmajor && !ck_tile::is_gfx125_supported())
    {
        std::cerr << "row-major MXFP8 V has instances only on gfx1250" << std::endl;
        return fwd_result::no_instance;
    }

    if(p_drop < 0.0f || p_drop > 1.0f)
    {
        std::cerr << "The value of p_drop should be 0~1" << std::endl;
        return fwd_result::invalid_args;
    }

    // Every descale is dequantized_max/quantized_max with quantized_max taken as the format
    // maximum, which treats the tensors as the image of an fp32 tensor whose amax is qkv_max.
    // That only describes a fill saturating the format, and init=3 alone does. Under any other
    // fill the descale contradicts its own tensor: at init=uf the logits land near 1e-4, a sink
    // token becomes the row maximum, every P value collapses onto one number and its rounding
    // turns into a pure gain on the output. Only validation reads those numbers, so a timing-only
    // run is left alone.
    if(qscale.type != quant_scale_enum::no_scale && init_method != "3" && do_validation != 0)
    {
        std::cerr << "qscale=" << qscale_str << " requires -init=3 when validating" << std::endl;
        return fwd_result::invalid_args;
    }

    bool s_randval = false;
    if(p_drop > 0.0f && do_validation)
    {
        s_randval = true;
    }

#if !CK_TILE_FMHA_FWD_SPLITKV_API
    if(num_splits != 1)
    {
        std::cerr << "split-kv is not supported. ignoring the 'num_splits' option" << std::endl;
        num_splits = 1;
    }
#endif

    const ck_tile::index_t block_scale_size_kv_ =
        block_scale_kv > 0 ? block_scale_kv
                           : fmha_fwd_block_scale_size_kv(data_type, hdim_q, hdim_v);

    const auto seqstart_q_host              = to_seqstarts(seqlen_qs);
    const auto seqstart_k_host              = to_seqstarts(seqlen_ks);
    const auto seqstart_q_with_padding_host = to_seqstarts(seqlen_qpads);
    const auto seqstart_k_with_padding_host = to_seqstarts(seqlen_kpads);

    // Optional batch-mode cumulative seqlen overrides
    std::vector<ck_tile::index_t> cuq_cum, cukv_cum;
    if(mode == mode_enum::batch)
    {
        auto calculate_cumulative = [&](std::vector<ck_tile::index_t>& per_batch_vec,
                                        std::vector<ck_tile::index_t>& cum_vec) {
            if(!per_batch_vec.empty() && per_batch_vec[0] != -1)
            {
                if(per_batch_vec.size() < static_cast<size_t>(batch))
                {
                    per_batch_vec.resize(batch, per_batch_vec.back());
                }
                cum_vec.resize(batch + 1);
                cum_vec[0] = 0;
                for(int i = 0; i < batch; ++i)
                    cum_vec[i + 1] = cum_vec[i] + per_batch_vec[i];
            }
        };

        calculate_cumulative(q_eff_lens_per_batch, cuq_cum);
        calculate_cumulative(kv_eff_lens_per_batch, cukv_cum);
    }

    // accumulation numbers for performance evaluation
    std::size_t flop = 0, num_byte = 0;
    auto max_seqlen_q =
        std::numeric_limits<int32_t>::min(); // we will use max seqlen to decide grid size
    int32_t i_block_scale_q                          = 0;
    int32_t i_block_scale_k                          = 0;
    int32_t i_seqstart_v_scale                       = 0;
    std::vector<int32_t> block_scale_seqstart_q_host = {0};
    std::vector<int32_t> block_scale_seqstart_k_host = {0};
    std::vector<int32_t> seqstart_v_scale_host       = {0};
    auto max_seqlen_k                                = std::numeric_limits<int32_t>::min();
    {
        for(ck_tile::index_t wb = 0; wb < batch; ++wb)
        {
            const int32_t real_seqlen_q = seqstart_q_host[wb + 1] - seqstart_q_host[wb];
            const int32_t real_seqlen_k = seqstart_k_host[wb + 1] - seqstart_k_host[wb];

            if(max_seqlen_q < real_seqlen_q)
            {
                max_seqlen_q = real_seqlen_q;
            }

            if(max_seqlen_k < real_seqlen_k)
            {
                max_seqlen_k = real_seqlen_k;
            }
            if(qscale.type == quant_scale_enum::blockscale)
            {
                i_block_scale_q += ck_tile::integer_divide_ceil(real_seqlen_q, block_scale_size_q_);
                i_block_scale_k +=
                    ck_tile::integer_divide_ceil(real_seqlen_k, block_scale_size_kv_);
                block_scale_seqstart_q_host.push_back(i_block_scale_q);
                block_scale_seqstart_k_host.push_back(i_block_scale_k);
            }
            else if(qscale.type == quant_scale_enum::mx)
            {
                i_seqstart_v_scale +=
                    ck_tile::integer_divide_ceil(real_seqlen_k, kVScaleGranularity);
                seqstart_v_scale_host.push_back(i_seqstart_v_scale);
            }

            flop += nhead * (static_cast<std::size_t>(2) * mask.get_unmaskarea() * hdim_q +
                             static_cast<std::size_t>(2) * mask.get_unmaskarea() * hdim_v);

            num_byte += nhead * (sizeof(QDataType) * real_seqlen_q * hdim_q /
                                     ck_tile::numeric_traits<QDataType>::PackedSize +
                                 sizeof(ODataType) * real_seqlen_q * hdim_v);
            num_byte += nhead_k * (sizeof(KDataType) * real_seqlen_k * hdim_q /
                                       ck_tile::numeric_traits<KDataType>::PackedSize +
                                   sizeof(VDataType) * hdim_v * real_seqlen_k /
                                       ck_tile::numeric_traits<VDataType>::PackedSize);
        }
    }

    const ck_tile::index_t max_num_page_blocks =
        (0 < page_block_size
             ? batch * std::max(1, ck_tile::integer_divide_ceil(max_seqlen_k, page_block_size))
             : 0);

    // legalize num_splits according to other options (the heuristic's choice, num_splits < 1,
    // is made past the pack_gqa decision below, on the shape the kernel runs)
    [[maybe_unused]] const bool auto_num_splits = num_splits < 1; // (read with split-KV only)
    if(128 < num_splits)
    {
        std::cerr << "num_splits greater than 128 is not supported" << std::endl;
        return fwd_result::invalid_args;
    }

    // Runs after num_splits is resolved: the heuristic turns 0 into a real
    // count, and whether split-KV is reachable decides the page size accepted here.
    // batch_prefill takes any page size; the other paged pipelines need a page
    // that holds a whole K/V tile. gfx1100 is the exception -- it has a bn0=32
    // split-KV tile and the pipeline merges a tile straddling one page, so it
    // serves the 16-row pages vLLM allocates.
    const bool need_aligned_page = (CK_TILE_FMHA_FWD_APPENDKV_API || CK_TILE_FMHA_FWD_SPLITKV_API ||
                                    CK_TILE_FMHA_FWD_PAGEDKV_API);
    const bool requires_splitkv_page_support =
        CK_TILE_FMHA_FWD_SPLITKV_API && 0 < page_block_size && page_block_size % 128 != 0 &&
        !(0 < seqlen_knew) && !(0 < rotary_dim) &&
        ck_tile::get_device_name().compare(0, 7, "gfx1100") == 0;
    const ck_tile::index_t page_alignment = requires_splitkv_page_support ? 16 : 128;
    if(need_aligned_page && 0 < page_block_size && !(page_block_size % page_alignment == 0))
    {
        std::cerr << "only paged-kvcache block size divisible by " << page_alignment
                  << " are currently supported" << std::endl;
        return fwd_result::invalid_args;
    }
#if CK_TILE_FMHA_FWD_SPLITKV_API || CK_TILE_FMHA_FWD_PAGEDKV_API
    if(0 < p_drop && (1 < num_splits || use_kvcache))
    {
        std::cerr << "dropout is not supported by split-kv kernels. ignoring the 'p_drop' option"
                  << std::endl;
        p_drop = 0.0f;
    }
#endif

    static const auto get_lengths = [](bool permute,
                                       ck_tile::index_t b /*batch*/,
                                       ck_tile::index_t h /*nhead*/,
                                       ck_tile::index_t s /*seqlen*/,
                                       ck_tile::index_t d /*hdim*/) {
        if(permute)
            return std::array<ck_tile::index_t, 4>{b, h, s, d};
        else
            return std::array<ck_tile::index_t, 4>{b, s, h, d};
    };

    // host memory for storing all the tensor elements
    const ck_tile::index_t shape_batch = (mode == mode_enum::batch ? batch : 1);
    // physical(padded) total seqlen_q for group when s_qpad is provided; else use logical
    const ck_tile::index_t shape_seqlen_q =
        (mode == mode_enum::batch ? seqlen_qs[0]
                                  : (has_group_q_padding && !seqstart_q_with_padding_host.empty()
                                         ? seqstart_q_with_padding_host.back()
                                         : seqstart_q_host.back()));
    const ck_tile::index_t shape_seqlen_k =
        (mode == mode_enum::batch ? seqlen_ks[0]
                                  : (has_group_k_padding && !seqstart_k_with_padding_host.empty()
                                         ? seqstart_k_with_padding_host.back()
                                         : seqstart_k_host.back()));

    const auto init_traits = [&](auto& traits) {
        traits.hdim_q        = hdim_q;
        traits.hdim_v        = hdim_v;
        traits.data_type     = data_type;
        traits.is_v_rowmajor = is_v_rowmajor;

        if constexpr(std::is_same_v<fmha_fwd_appendkv_traits, std::decay_t<decltype(traits)>>)
        {
            traits.rope_type = (0 < rotary_dim ? (is_rotary_interleaved ? rope_enum::interleaved
                                                                        : rope_enum::half_rotated)
                                               : rope_enum::none);
        }
        else // fmha_fwd_traits or fmha_splitkv_traits
        {
            traits.is_group_mode       = (mode == mode_enum::group);
            traits.has_logits_soft_cap = 0.f < logits_soft_cap;
            traits.mask_type           = mask.type;
            traits.bias_type           = bias.type;
            traits.has_sink            = (mask.sink > 0 || init_sink_value != 0) ? true : false;
            traits.has_lse             = lse;

            if constexpr(std::is_same_v<fmha_fwd_traits, std::decay_t<decltype(traits)>>)
            {
                traits.has_dropout = (p_drop > 0.0f);
                traits.qscale_type = qscale.type;
            }
            else if constexpr(std::is_same_v<fmha_fwd_splitkv_traits,
                                             std::decay_t<decltype(traits)>>)
            {
                traits.qscale_type = qscale.type;
            }
            else if constexpr(std::is_same_v<fmha_fwd_pagedkv_traits,
                                             std::decay_t<decltype(traits)>>)
            {
                traits.use_pagedkv = (0 < page_block_size);
            }
            else if constexpr(std::is_same_v<fmha_batch_prefill_traits,
                                             std::decay_t<decltype(traits)>>)
            {
                traits.has_dropout = (p_drop > 0.0f);
                traits.qscale_type = qscale.type;
                traits.kv_memory_layout =
                    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
                traits.kv_lookup_table =
                    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
                traits.page_size = page_block_size;
            }
        }
    };

    // Compute Pack-GQA dimensions early so buffer allocations use the right sizes
    const int nhead_ratio = nhead / nhead_k;
    // whether folding the heads would leave this short query too few blocks without a split
    const bool pack_gqa_costs_parallelism_ = nhead_ratio > 1 && pack_gqa_costs_parallelism(
                                                                    [&] {
                                                                        fmha_fwd_traits traits;
                                                                        init_traits(traits);
                                                                        return traits;
                                                                    }(),
                                                                    shape_batch,
                                                                    nhead,
                                                                    nhead_ratio,
                                                                    shape_seqlen_q);
    int pack_gqa_nhead    = nhead;
    int pack_gqa_seqlen_q = shape_seqlen_q;
    if(pack_gqa && nhead_ratio > 1 && mask.type == mask_enum::no_mask &&
       bias.type == bias_enum::no_bias && i_perm && o_perm && mode == mode_enum::batch &&
       q_eff_lens_per_batch.empty() && kv_eff_lens_per_batch.empty() &&
       qscale.type != quant_scale_enum::mx)
    {
        // sink is one logit per logical Q head, but packing folds those heads into seqlen and
        // the kernel indexes sink_ptr by its own head index, which is the K head. Alibi and the
        // perhead descale are per-Q-head for the same reason and are excluded as well.
        if(init_sink_value != 0)
        {
            std::cerr << "pack_gqa is not supported with a sink. ignoring the 'pack_gqa' option"
                      << std::endl;
        }
        else if(qscale.type == quant_scale_enum::perhead)
        {
            std::cerr << "pack_gqa is not supported with the perhead quant scale. ignoring the "
                         "'pack_gqa' option"
                      << std::endl;
        }
        else if(qscale.type == quant_scale_enum::blockscale &&
                shape_seqlen_q % block_scale_size_q_ != 0)
        {
            std::cerr << "pack_gqa needs seqlen_q to be a multiple of block_scale_size_q ("
                      << shape_seqlen_q << " % " << block_scale_size_q_
                      << "). ignoring the 'pack_gqa' option" << std::endl;
        }
        // split-KV restores the parallelism the folded heads give up: a requested split here,
        // one left to the heuristic once it is chosen (below)
        else if(num_splits == 1 && pack_gqa_costs_parallelism_)
        {
            std::cerr << "pack_gqa would leave this short query too few blocks on a small grid "
                         "(see pack_gqa_costs_parallelism). ignoring the 'pack_gqa' option"
                      << std::endl;
        }
        else
        {
            pack_gqa_nhead    = nhead_k;
            pack_gqa_seqlen_q = nhead_ratio * shape_seqlen_q;
        }
    }

    // the split count the heuristic picks, on the packed shape where pack_gqa folds the heads
    if(num_splits < 1)
    {
        // gfx125's split-KV instances are TDM ones (qr_tdm_pingpong, qr_tdm): they split only
        // the tiles inside the mask range, and decide on whole tiles of 64 keys whether the
        // sink reaches the window
        const bool tdm             = ck_tile::is_gfx125_supported();
        const int seqlen_k_in_mask = [&]() {
            if(mask.type == mask_enum::no_mask || !tdm)
                return max_seqlen_k;
            const ck_tile::SimplifiedGenericAttentionMask<true> range_mask{
                ck_tile::make_generic_attention_mask_coordinates_from_lr_window(
                    mask.left,
                    mask.right,
                    mask.sink,
                    max_seqlen_q,
                    max_seqlen_k,
                    mask.type == mask_enum::mask_top_left)};
            const int start =
                range_mask.GetSinkTileRangeAlongX(0, ck_tile::number<1>{}, ck_tile::number<64>{})
                    .at(ck_tile::number<1>{});
            const int end = range_mask
                                .GetSinkTileRangeAlongX(
                                    max_seqlen_q - 1, ck_tile::number<1>{}, ck_tile::number<64>{})
                                .at(ck_tile::number<2>{});
            return std::max(end - start, 0);
        }();
        // the calls qr_tdm_pingpong's split-KV takes (else qr_tdm's): no KV cache / paged KV
        // or batch-mode K padding
        const int ratio     = nhead / std::max(nhead_k, 1);
        const bool has_sink = mask.sink > 0 || init_sink_value != 0;
        const bool has_bias = bias.type != bias_enum::no_bias;
        const bool pingpong_split =
            tdm && !use_kvcache &&
            !(mode == mode_enum::batch && !seqlen_kpads.empty() && 0 <= seqlen_kpads[0]);
        // single-query GQA heads the split kernel folds into one tile's rows: pingpong up to
        // 16 a KV head, batch mode without a bias; the others without a bias, with a mask or a
        // sink only the TDM ones and not with both
        const bool merge_rule =
            pingpong_split
                ? mode == mode_enum::batch && !has_bias && ratio <= 16
                : bias.type == bias_enum::no_bias &&
                      (mask.type == mask_enum::no_mask ? (!has_sink || tdm) : (tdm && !has_sink));
        const auto heuristic_splits = [&](bool packed) {
            // split-KV takes no padding or effective lengths (rejected above for num_splits > 1)
            if(has_group_padding || has_batch_padding)
                return 1;
            const bool merge_heads = !packed && max_seqlen_q == 1 && ratio > 1 && merge_rule;
            return override_num_splits_if_necessary(batch,
                                                    packed ? pack_gqa_nhead : nhead,
                                                    nhead_k,
                                                    packed ? pack_gqa_seqlen_q : max_seqlen_q,
                                                    seqlen_k_in_mask,
                                                    hdim_q,
                                                    hdim_v,
                                                    p_drop,
                                                    num_splits,
                                                    static_cast<int>(sizeof(KDataType)),
                                                    merge_heads);
        };
        const bool packed = pack_gqa_nhead != nhead;
        int picked        = heuristic_splits(packed);
        // folded heads the heuristic leaves unsplit give up the parallelism they cost
        if(packed && picked <= 1 && pack_gqa_costs_parallelism_)
        {
            std::cerr << "pack_gqa would leave this short query too few blocks on a small grid "
                         "(see pack_gqa_costs_parallelism). ignoring the 'pack_gqa' option"
                      << std::endl;
            pack_gqa_nhead    = nhead;
            pack_gqa_seqlen_q = shape_seqlen_q;
            picked            = heuristic_splits(false);
        }
        num_splits = picked;
    }

    const ck_tile::index_t num_block_scale_q =
        (mode == mode_enum::batch)
            ? ck_tile::integer_divide_ceil(shape_seqlen_q, block_scale_size_q_)
            : i_block_scale_q;
    const ck_tile::index_t num_block_scale_kv =
        (mode == mode_enum::batch)
            ? ck_tile::integer_divide_ceil(shape_seqlen_k, block_scale_size_kv_)
            : i_block_scale_k;

    ck_tile::HostTensor<QDataType> q_host(
        get_lengths(i_perm, shape_batch, nhead, shape_seqlen_q, hdim_q));
    ck_tile::HostTensor<SMPLComputeDataType> sink_host({nhead});
    ck_tile::HostTensor<KDataType> k_host(
        0 < page_block_size
            ? get_lengths(i_perm, max_num_page_blocks, nhead_k, page_block_size, hdim_q)
            : get_lengths(i_perm, shape_batch, nhead_k, shape_seqlen_k, hdim_q));
    /// NOTICE: always use same shape for knew_host & vnew_host in batch/group mode
    ck_tile::HostTensor<KDataType> knew_host(
        0 < seqlen_knew
            ? get_lengths(i_perm, batch, nhead_k, seqlen_knew, hdim_q)
            : std::array<ck_tile::index_t, 4>{1, 1, 1, 1} /* dummy shape for simplifying code */);
    ck_tile::HostTensor<VDataType> v_host(
        0 < page_block_size
            ? (is_v_rowmajor
                   ? get_lengths(i_perm, max_num_page_blocks, nhead_k, page_block_size, hdim_v)
                   : get_lengths(i_perm, max_num_page_blocks, nhead_k, hdim_v, page_block_size))
            : (is_v_rowmajor ? get_lengths(i_perm, shape_batch, nhead_k, shape_seqlen_k, hdim_v)
                             : get_lengths(i_perm, shape_batch, nhead_k, hdim_v, shape_seqlen_k)));
    ck_tile::HostTensor<VDataType> vnew_host(
        0 < seqlen_knew
            ? (is_v_rowmajor ? get_lengths(i_perm, batch, nhead_k, seqlen_knew, hdim_v)
                             : get_lengths(i_perm, batch, nhead_k, hdim_v, seqlen_knew))
            : std::array<ck_tile::index_t, 4>{1, 1, 1, 1} /* dummy shape for simplifying code */);
    ck_tile::HostTensor<BiasDataType> bias_host(
        bias.type == bias_enum::elementwise_bias
            ? get_lengths(i_perm, 1, 1, shape_seqlen_q, max_seqlen_k)
            : std::array<ck_tile::index_t, 4>{1, 1, 1, 1} /* dummy shape for simplifying code */);

    ck_tile::HostTensor<SaccDataType> alibi_slope_host(
        bias.type == bias_enum::alibi
            ? (bias.rank_info == 0 ? std::array<ck_tile::index_t, 2>{1, nhead}
                                   : std::array<ck_tile::index_t, 2>{batch, nhead})
            : std::array<ck_tile::index_t, 2>{1, 1});

    auto [rotary_cos_host, rotary_sin_host] = generate_rotary_cos_sin<KDataType>(
        std::max(shape_seqlen_q, shape_seqlen_k), rotary_dim, next_seed());

    ck_tile::HostTensor<LSEDataType> lse_acc_host(
        1 < num_splits || use_kvcache ? std::array<ck_tile::index_t, 4>{shape_batch,
                                                                        pack_gqa_nhead,
                                                                        num_splits,
                                                                        pack_gqa_seqlen_q}
                                      : std::array<ck_tile::index_t, 4>{1, 1, 1, 1});
    ck_tile::HostTensor<OaccDataType> o_acc_host(
        1 < num_splits || use_kvcache ? std::array<ck_tile::index_t, 5>{shape_batch,
                                                                        pack_gqa_nhead,
                                                                        num_splits,
                                                                        pack_gqa_seqlen_q,
                                                                        hdim_v}
                                      : std::array<ck_tile::index_t, 5>{1, 1, 1, 1, 1});

    const ck_tile::index_t hdim_q_scale = ck_tile::integer_divide_ceil(hdim_q, kQKScaleGranularity);
    // batch mode stores V scales per batch; group mode packs all batches along seqlen
    const ck_tile::index_t shape_seqlen_v_scale =
        (mode == mode_enum::batch)
            ? ck_tile::integer_divide_ceil(shape_seqlen_k, kVScaleGranularity)
            : seqstart_v_scale_host.back();

    ck_tile::HostTensor<QScaleDataType> q_descale_host({1});
    ck_tile::HostTensor<KScaleDataType> k_descale_host({1});
    ck_tile::HostTensor<VScaleDataType> v_descale_host({1});
    if constexpr(is_mx)
    {
        q_descale_host = ck_tile::HostTensor<QScaleDataType>(
            get_lengths(i_perm, shape_batch, nhead, shape_seqlen_q, hdim_q_scale));
        k_descale_host = ck_tile::HostTensor<KScaleDataType>(
            get_lengths(i_perm, shape_batch, nhead_k, shape_seqlen_k, hdim_q_scale));
        v_descale_host = ck_tile::HostTensor<VScaleDataType>(
            get_lengths(i_perm, shape_batch, nhead_k, hdim_v, shape_seqlen_v_scale));
    }
    else if(qscale.type == quant_scale_enum::blockscale)
    {
        q_descale_host = ck_tile::HostTensor<QScaleDataType>(
            std::array<ck_tile::index_t, 3>{shape_batch, nhead, num_block_scale_q});
        k_descale_host = ck_tile::HostTensor<KScaleDataType>(
            std::array<ck_tile::index_t, 3>{shape_batch, nhead_k, num_block_scale_kv});
        v_descale_host = ck_tile::HostTensor<VScaleDataType>(
            std::array<ck_tile::index_t, 3>{shape_batch, nhead_k, num_block_scale_kv});
    }
    else if(qscale.type == quant_scale_enum::perhead)
    {
        // one scale per (batch, head): group mode needs the batch axis too, not shape_batch
        q_descale_host =
            ck_tile::HostTensor<QScaleDataType>(std::array<ck_tile::index_t, 2>{batch, nhead});
        k_descale_host =
            ck_tile::HostTensor<KScaleDataType>(std::array<ck_tile::index_t, 2>{batch, nhead_k});
        v_descale_host =
            ck_tile::HostTensor<VScaleDataType>(std::array<ck_tile::index_t, 2>{batch, nhead_k});
    }

    // batch mode of lse data layout is [batch, nhead, seqlen_q]
    // group mode of lse data layout is [nhead, total_seqlen_q]
    ck_tile::HostTensor<LSEDataType> lse_host(
        lse ? std::array<ck_tile::index_t, 3>{shape_batch, pack_gqa_nhead, pack_gqa_seqlen_q}
            : std::array<ck_tile::index_t, 3>{1, 1, 1} /* dummy shape for simplifying code */);
    // per-row max logits, same layout as lse; NaN until written, so rows left unwritten fail
    ck_tile::HostTensor<LSEDataType> max_logits_host(
        store_max_logits
            ? std::array<ck_tile::index_t, 3>{shape_batch, pack_gqa_nhead, pack_gqa_seqlen_q}
            : std::array<ck_tile::index_t, 3>{1, 1, 1});
    max_logits_host.ForEach(
        [](auto& self, auto idx) { self(idx) = std::numeric_limits<LSEDataType>::quiet_NaN(); });

    ck_tile::HostTensor<ODataType> o_host(
        get_lengths(o_perm, shape_batch, pack_gqa_nhead, pack_gqa_seqlen_q, hdim_v));

    ck_tile::HostTensor<RandValOutputDataType> randval_host(
        p_drop > 0 ? get_lengths(true, shape_batch, pack_gqa_nhead, pack_gqa_seqlen_q, max_seqlen_k)
                   : std::array<ck_tile::index_t, 4>{1, 1, 1, 1});

    ck_tile::HostTensor<int32_t> block_table_host(
        0 < page_block_size ? std::array<ck_tile::index_t, 2>{batch, max_num_page_blocks / batch}
                            : std::array<ck_tile::index_t, 2>{1, 1});

    ck_tile::HostTensor<int32_t> cache_batch_idx_host(use_cache_batch_idx
                                                          ? std::array<ck_tile::index_t, 1>{batch}
                                                          : std::array<ck_tile::index_t, 1>{1});
    if(init_method == "ui" || init_method == "0")
    {
        ck_tile::FillUniformDistributionIntegerValue<QDataType>{-3.f, 3.f, next_seed()}(q_host);
        ck_tile::FillUniformDistributionIntegerValue<KDataType>{-3.f, 3.f, next_seed()}(k_host);
        ck_tile::FillUniformDistributionIntegerValue<KDataType>{-3.f, 3.f, next_seed()}(knew_host);
        ck_tile::FillUniformDistributionIntegerValue<VDataType>{-3.f, 3.f, next_seed()}(v_host);
        ck_tile::FillUniformDistributionIntegerValue<VDataType>{-3.f, 3.f, next_seed()}(vnew_host);
        ck_tile::FillUniformDistributionIntegerValue<BiasDataType>{-3.f, 3.f, next_seed()}(
            bias_host);
    }

    else if(init_method == "ni")
    {
        ck_tile::FillNormalDistributionIntegerValue<QDataType>{-3.f, 3.f, next_seed()}(q_host);
        ck_tile::FillNormalDistributionIntegerValue<KDataType>{-3.f, 3.f, next_seed()}(k_host);
        ck_tile::FillNormalDistributionIntegerValue<KDataType>{-3.f, 3.f, next_seed()}(knew_host);
        ck_tile::FillNormalDistributionIntegerValue<VDataType>{-3.f, 3.f, next_seed()}(v_host);
        ck_tile::FillNormalDistributionIntegerValue<VDataType>{-3.f, 3.f, next_seed()}(vnew_host);
        ck_tile::FillNormalDistributionIntegerValue<BiasDataType>{-3.f, 3.f, next_seed()}(
            bias_host);
    }
    else if(init_method == "uf" || init_method == "1")
    {
        ck_tile::FillUniformDistribution<QDataType>{0.f, 1.f, next_seed()}(q_host);
        ck_tile::FillUniformDistribution<KDataType>{0.f, 1.f, next_seed()}(k_host);
        ck_tile::FillUniformDistribution<KDataType>{0.f, 1.f, next_seed()}(knew_host);
        ck_tile::FillUniformDistribution<VDataType>{0.f, 1.f, next_seed()}(v_host);
        ck_tile::FillUniformDistribution<VDataType>{0.f, 1.f, next_seed()}(vnew_host);
        ck_tile::FillUniformDistribution<BiasDataType>{0.f, 1.f, next_seed()}(bias_host);
    }
    else if(init_method == "nf")
    {
        ck_tile::FillNormalDistribution<QDataType>{0.f, 3.f, next_seed()}(q_host);
        ck_tile::FillNormalDistribution<KDataType>{0.f, 3.f, next_seed()}(k_host);
        ck_tile::FillNormalDistribution<KDataType>{0.f, 3.f, next_seed()}(knew_host);
        ck_tile::FillNormalDistribution<VDataType>{0.f, 3.f, next_seed()}(v_host);
        ck_tile::FillNormalDistribution<VDataType>{0.f, 3.f, next_seed()}(vnew_host);
        ck_tile::FillNormalDistribution<BiasDataType>{0.f, 3.f, next_seed()}(bias_host);
    }
    else if(init_method == "tf" || init_method == "2")
    {
        ck_tile::FillTrigValue<QDataType>{}(q_host);
        ck_tile::FillTrigValue<KDataType>{}(k_host);
        ck_tile::FillTrigValue<KDataType>{}(knew_host);
        ck_tile::FillTrigValue<VDataType>{}(v_host);
        ck_tile::FillTrigValue<VDataType>{}(vnew_host);
        ck_tile::FillTrigValue<BiasDataType>{}(bias_host);
    }
    else if(init_method == "3")
    {
        float q_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<QDataType>::max());
        float k_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<KDataType>::max());
        float v_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<VDataType>::max());

        ck_tile::FillUniformDistribution<QDataType>{-q_dtype_max, q_dtype_max, next_seed()}(q_host);
        ck_tile::FillUniformDistribution<KDataType>{-k_dtype_max, k_dtype_max, next_seed()}(k_host);
        ck_tile::FillUniformDistribution<KDataType>{-k_dtype_max, k_dtype_max, next_seed()}(
            knew_host);
        ck_tile::FillUniformDistribution<VDataType>{-v_dtype_max, v_dtype_max, next_seed()}(v_host);
        ck_tile::FillUniformDistribution<VDataType>{-v_dtype_max, v_dtype_max, next_seed()}(
            vnew_host);
        ck_tile::FillUniformDistribution<BiasDataType>{0.f, 1.f, next_seed()}(bias_host);
    }
    if(bias.type == bias_enum::alibi)
    {
        auto slopes = ck_tile::get_alibi_slopes<SaccDataType>(nhead);
        assert(slopes.size() == static_cast<std::size_t>(nhead));
        if(bias.rank_info == 0)
        {
            // alibi in 1*h
            std::copy(slopes.begin(), slopes.end(), alibi_slope_host.begin());
        }
        else
        {
            // alibi in b*h
            for(auto i_b = 0; i_b < batch; i_b++)
            {
                std::copy(slopes.begin(), slopes.end(), alibi_slope_host.begin() + i_b * nhead);
            }
        }
    }

    if constexpr(is_mx)
    {
        auto gen_scales = [&](auto& scales, auto data, float range) {
            using DataType  = decltype(data);
            using ScaleType = ck_tile::remove_cvref_t<decltype(*scales.begin())>;
            if constexpr(std::is_same_v<ScaleType, ck_tile::e8m0_t>)
            {
                const float base =
                    -std::log2(ck_tile::type_convert<float>(ck_tile::numeric<DataType>::max()));
                // e8m0_t is basically an exponent of float32
                // When scales are applied to tensor values, value * exp2(base - range) is around
                // 0.125 and value * exp2(base + range) is around 8 for all types (fp8/bf8/fp4)
                ck_tile::HostTensor<float> pow2(scales.get_lengths());
                ck_tile::FillUniformDistributionIntegerValue<float>{
                    base - range, base + range, next_seed()}(pow2);
                scales.ForEach([&](auto& self, const auto& i) {
                    self(i) = ck_tile::type_convert<ScaleType>(std::exp2(pow2(i)));
                });
            }
            else
            {
                static_assert(false);
            }
        };
        gen_scales(q_descale_host, QDataType{}, 3);
        gen_scales(k_descale_host, KDataType{}, 3);
        // When P is fp4, only 8 values (0, 0.5, 1, 1.5, 2, 3, 4, 6) are used to quantize P.
        // When P is fp6, only 32 values (0 .. 7.5) are used.
        // Too large V values can create rare error outliers between host (no quantization) and
        // device ("running" FA softmax + quantization), here we reduce max value by using smaller
        // range of V scales.
        gen_scales(v_descale_host,
                   VDataType{},
                   ck_tile::is_any_of<typename TypeConfig::PDataType,
                                      ck_tile::pk_fp4_t,
                                      ck_tile::pk_fp6x16_t>::value
                       ? 1
                       : 3);
    }
    else if(qscale.type == quant_scale_enum::pertensor)
    {
        float q_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<QDataType>::max());
        float k_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<KDataType>::max());
        float v_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<VDataType>::max());

        float qkv_max = 3.f;

        q_descale_host(0) = qkv_max / q_dtype_max;
        k_descale_host(0) = qkv_max / k_dtype_max;
        v_descale_host(0) = qkv_max / v_dtype_max;
    }
    else if(qscale.type == quant_scale_enum::blockscale)
    {
        float q_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<QDataType>::max());
        float k_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<KDataType>::max());
        float v_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<VDataType>::max());

        float qkv_max       = 3.f;
        float max_descale_q = qkv_max / q_dtype_max;
        float max_descale_k = qkv_max / k_dtype_max;
        float max_descale_v = qkv_max / v_dtype_max;

        // Keep the band narrow. Neighbouring entries still differ, so an index off-by-one
        // changes the answer, but no KV block dominates the softmax: the pipeline folds
        // k_descale into s_acc per N-block, so a wide spread there would peak every row onto
        // whichever block carries the largest scale and collapse the effective key count.
        ck_tile::FillUniformDistribution<float>{max_descale_q * 0.8f, max_descale_q, next_seed()}(
            q_descale_host);
        ck_tile::FillUniformDistribution<float>{max_descale_k * 0.8f, max_descale_k, next_seed()}(
            k_descale_host);

        if(ck_tile::is_gfx125_supported())
        {
            // qr_tdm carries v_descale in an E8M0 operand, so sample exact powers of two.
            ck_tile::FillUniformScaleDistribution<ck_tile::e8m0_t>{
                max_descale_v / 8.f, max_descale_v, next_seed()}(v_descale_host);
        }
        else
        {
            ck_tile::FillUniformDistribution<float>{
                max_descale_v * 0.8f, max_descale_v, next_seed()}(v_descale_host);
        }
    }
    else if(qscale.type == quant_scale_enum::perhead)
    {
        float q_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<QDataType>::max());
        float k_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<KDataType>::max());
        float v_dtype_max = ck_tile::type_convert<float>(ck_tile::numeric<VDataType>::max());

        float qkv_max       = 3.f;
        float max_descale_q = qkv_max / q_dtype_max;
        float max_descale_k = qkv_max / k_dtype_max;
        float max_descale_v = qkv_max / v_dtype_max;

        ck_tile::FillUniformDistribution<float>{max_descale_q * 0.8f, max_descale_q, next_seed()}(
            q_descale_host);
        ck_tile::FillUniformDistribution<float>{max_descale_k * 0.8f, max_descale_k, next_seed()}(
            k_descale_host);
        ck_tile::FillUniformDistribution<float>{max_descale_v * 0.8f, max_descale_v, next_seed()}(
            v_descale_host);
    }

    iota_shuffle(block_table_host.begin(), block_table_host.end(), 0, random_engine);
    iota_shuffle(cache_batch_idx_host.begin(), cache_batch_idx_host.end(), 0, random_engine);
    if(init_sink_value != 0)
    {
        // Keep the sink small and centered near zero. A sink far above rowmax makes
        // lse_new = log(exp(lse_old) + exp(sink)) saturate to sink, so P_sink -> 1 while every
        // regular token weight is scaled by exp(lse_old - lse_new) -> 0. The output then collapses
        // toward zero and stops depending on which K/V, bias or randval tiles were read, which
        // hides tile-window offset bugs in the sink path.
        ck_tile::FillUniformDistribution<SMPLComputeDataType>{-1.f, 1.f, next_seed()}(sink_host);
    }
    ck_tile::DeviceMem q_buf(q_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem k_buf(k_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem v_buf(v_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem sink_buf(sink_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem knew_buf(knew_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem vnew_buf(vnew_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem bias_buf(bias_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem q_descale_buf(q_descale_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem k_descale_buf(k_descale_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem v_descale_buf(v_descale_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem block_scale_seqstart_q_buf(block_scale_seqstart_q_host.size() *
                                                  sizeof(int32_t));
    ck_tile::DeviceMem block_scale_seqstart_k_buf(block_scale_seqstart_k_host.size() *
                                                  sizeof(int32_t));
    ck_tile::DeviceMem scale_seqstart_v_buf(seqstart_v_scale_host.size() * sizeof(int32_t));
    ck_tile::DeviceMem lse_acc_buf(lse_acc_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem o_acc_buf(o_acc_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem lse_buf(lse_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem max_logits_buf(max_logits_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem o_buf(o_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem seqstart_q_buf(seqstart_q_host.size() * sizeof(int32_t));
    ck_tile::DeviceMem seqstart_k_buf(seqstart_k_host.size() * sizeof(int32_t));
    ck_tile::DeviceMem seqstart_q_padded_buf(seqstart_q_with_padding_host.empty()
                                                 ? 0
                                                 : seqstart_q_with_padding_host.size() *
                                                       sizeof(int32_t));
    ck_tile::DeviceMem seqstart_k_padded_buf(
        seqlen_kpads[0] < 0 ? 0 : seqstart_k_with_padding_host.size() * sizeof(int32_t));
    // Buffers for query per-sequence logical (unpadded) lengths (used in group mode with padding
    // enabled)
    ck_tile::DeviceMem seqlen_q_buf(has_group_q_padding ? seqlen_qs.size() * sizeof(int32_t) : 0);
    // Buffers for key/value per-sequence logical (unpadded) lengths (used in batch mode with
    // kvcache or group mode with padding enabled)
    // batch_prefill (group+kvcache) also needs per-batch seqlen_k for VLLM_BLOCK_TABLE_2D
    const bool need_seqlen_k_buf = (mode == mode_enum::batch && use_kvcache) ||
                                   has_group_k_padding || (mode == mode_enum::group && use_kvcache);
    ck_tile::DeviceMem seqlen_k_buf(need_seqlen_k_buf ? seqlen_ks.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem cu_seqlen_q_buf(cuq_cum.empty() ? 0
                                                       : cuq_cum.size() * sizeof(ck_tile::index_t));
    ck_tile::DeviceMem cu_seqlen_kv_buf(
        cukv_cum.empty() ? 0 : cukv_cum.size() * sizeof(ck_tile::index_t));
    ck_tile::DeviceMem cache_seqlen_k_buf(
        need_append_kvcache ? cache_seqlen_ks.size() * sizeof(int32_t) : 0);
    ck_tile::DeviceMem rotary_cos_buf(rotary_cos_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem rotary_sin_buf(rotary_sin_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem drop_seed_buf(drop_prefs ? sizeof(uint64_t) : 0);
    ck_tile::DeviceMem drop_offset_buf(drop_prefs ? sizeof(uint64_t) : 0);
    ck_tile::DeviceMem randval_buf(randval_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem alibi_slope_buf(alibi_slope_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem block_table_buf(block_table_host.get_element_space_size_in_bytes());
    ck_tile::DeviceMem cache_batch_idx_buf(cache_batch_idx_host.get_element_space_size_in_bytes());

    // -kv_shared: K and V are one tensor, passed as the same buffer with the same strides
    if(kv_shared)
    {
        if constexpr(std::is_same_v<KDataType, VDataType>)
        {
            if(!(hdim_q == hdim_v && is_v_rowmajor && page_block_size <= 0 &&
                 !need_append_kvcache && !use_cache_batch_idx &&
                 k_host.get_lengths() == v_host.get_lengths()))
            {
                std::cerr << "kv_shared needs hdim_q == hdim_v, row-major V and no KV cache"
                          << std::endl;
                return fwd_result::invalid_args;
            }
            v_host = k_host;
        }
        else
        {
            std::cerr << "kv_shared needs one K/V data type" << std::endl;
            return fwd_result::invalid_args;
        }
    }

    q_buf.ToDevice(q_host.data());
    k_buf.ToDevice(k_host.data());
    v_buf.ToDevice(v_host.data());
    sink_buf.ToDevice(sink_host.data());
    knew_buf.ToDevice(knew_host.data());
    vnew_buf.ToDevice(vnew_host.data());
    bias_buf.ToDevice(bias_host.data());
    q_descale_buf.ToDevice(q_descale_host.data());
    k_descale_buf.ToDevice(k_descale_host.data());
    v_descale_buf.ToDevice(v_descale_host.data());
    block_scale_seqstart_q_buf.ToDevice(block_scale_seqstart_q_host.data());
    block_scale_seqstart_k_buf.ToDevice(block_scale_seqstart_k_host.data());
    scale_seqstart_v_buf.ToDevice(seqstart_v_scale_host.data());
    seqstart_q_buf.ToDevice(seqstart_q_host.data());
    // Keep logical starts in seqstart_k_buf; pass padded K via separate pointer
    seqstart_k_buf.ToDevice(seqstart_k_host.data());
    seqstart_q_padded_buf.ToDevice(
        seqstart_q_with_padding_host.empty() ? nullptr : seqstart_q_with_padding_host.data());
    seqstart_k_padded_buf.ToDevice(seqlen_kpads[0] < 0 ? nullptr
                                                       : seqstart_k_with_padding_host.data());
    cu_seqlen_q_buf.ToDevice(cuq_cum.empty() ? nullptr : cuq_cum.data());
    cu_seqlen_kv_buf.ToDevice(cukv_cum.empty() ? nullptr : cukv_cum.data());
    seqlen_q_buf.ToDevice(has_group_q_padding ? seqlen_qs.data() : nullptr);
    seqlen_k_buf.ToDevice(need_seqlen_k_buf ? seqlen_ks.data() : nullptr);
    cache_seqlen_k_buf.ToDevice(need_append_kvcache ? cache_seqlen_ks.data() : nullptr);
    rotary_cos_buf.ToDevice(rotary_cos_host.data());
    rotary_sin_buf.ToDevice(rotary_sin_host.data());
    drop_seed_buf.ToDevice(drop_prefs ? &drop_seed : nullptr);
    drop_offset_buf.ToDevice(drop_prefs ? &drop_offset : nullptr);
    alibi_slope_buf.ToDevice(alibi_slope_host.data());
    block_table_buf.ToDevice(block_table_host.data());
    cache_batch_idx_buf.ToDevice(cache_batch_idx_host.data());
    max_logits_buf.ToDevice(max_logits_host.data());

    // clang-format off
    auto layout_str = [&](bool permute){
        if(permute) return std::string("bhsd");
        else return std::string("bshd");
    };
    auto io_layout = [&](bool iperm_, bool operm_) {
        if(iperm_ == operm_) return layout_str(iperm_);
        else return layout_str(iperm_) + std::string("-") + layout_str(operm_);
    };
    // clang-format on

    std::cout << "[" << data_type << "|" << mode << "|" << io_layout(i_perm, o_perm)
              << "] b:" << batch << ", h:" << nhead << "/" << nhead_k << ", s:" << seqlen_qs[0]
              << "/" << seqlen_ks[0]
              << (seqlen_kpads[0] < 0 ? ""
                                      : (std::string("(") + std::to_string(seqlen_kpads[0]) + ")"))
              << ", d:" << hdim_q << "/" << hdim_v << ", scale_s:" << scale_s << ", bias:" << bias
              << ", p_drop:" << p_drop << ", lse:" << lse << ", qscale:" << qscale
              << ", mask:" << mask << ", v:" << (is_v_rowmajor ? "r" : "c");
#if CK_TILE_FMHA_FWD_APPENDKV_API
    if(0 < rotary_dim)
    {
        std::cout << ", rotary_dim:" << rotary_dim << "("
                  << (is_rotary_interleaved ? "inter" : "half") << ")";
    }
#endif
#if CK_TILE_FMHA_FWD_SPLITKV_API || CK_TILE_FMHA_FWD_PAGEDKV_API
    if(1 < num_splits)
    {
        std::cout << ", num_splits:" << num_splits;
    }
    if(0 < page_block_size)
    {
        std::cout << ", page_block_size:" << page_block_size;
    }
    if(use_cache_batch_idx)
    {
        std::cout << ", cache_batch_idx:" << use_cache_batch_idx;
    }
#endif
    // Padding / effective length diagnostic logging
    auto print_vec = [&](const char* label, const std::vector<int>& v) {
        if(v.empty())
            return;
        std::cout << ", " << label << ":[";
        for(std::size_t i = 0; i < v.size(); ++i)
        {
            if(i)
                std::cout << ",";
            std::cout << v[i];
        }
        std::cout << "]";
    };

    if(has_group_padding)
    {
        bool has_qpad = !seqstart_q_with_padding_host.empty();
        bool has_kpad = (seqlen_kpads[0] >= 0);
        if(has_qpad)
        {
            print_vec("q_logical", seqlen_qs);
            print_vec("q_padded", seqlen_qpads);
        }
        if(has_kpad)
        {
            print_vec("k_logical", seqlen_ks);
            print_vec("k_padded", seqlen_kpads);
        }
    }
    else if(has_batch_padding)
    {
        // derive effective lengths from cumulative arrays if present
        if(!cuq_cum.empty())
        {
            std::vector<int> eff_q(batch);
            for(int b_i = 0; b_i < batch; ++b_i)
                eff_q[b_i] = static_cast<int>(cuq_cum[b_i + 1] - cuq_cum[b_i]);
            print_vec("q_eff", eff_q);
        }
        if(!cukv_cum.empty())
        {
            std::vector<int> eff_kv(batch);
            for(int b_i = 0; b_i < batch; ++b_i)
                eff_kv[b_i] = static_cast<int>(cukv_cum[b_i + 1] - cukv_cum[b_i]);
            print_vec("kv_eff", eff_kv);
        }
    }

    std::cout << std::flush;

    // Pack-GQA: print status (dimensions already computed earlier for buffer allocation)
    if(pack_gqa_nhead != nhead)
    {
        std::cout << "[Pack-GQA] Enabled: nhead " << nhead << "->" << pack_gqa_nhead
                  << ", seqlen_q " << shape_seqlen_q << "->" << pack_gqa_seqlen_q << std::endl;
    }

    const auto init_args = [&,
                            pack_gqa_nhead_    = pack_gqa_nhead,
                            pack_gqa_seqlen_q_ = pack_gqa_seqlen_q,
                            k_paddings_        = seqlen_kpads](auto& args) {
        /// NOTE: we broadcast bias from [1, 1, seqlen_q, seqlen_k] to [batch, nhead, seqlen_q,
        ///       seqlen_k] in this example, hence both the 'batch_stride_bias' &
        ///       'nhead_stride_bias' are 0.
        // setup stride_* arguments
        const ck_tile::index_t stride_q    = (i_perm ? hdim_q : nhead * hdim_q);
        const ck_tile::index_t stride_k    = (i_perm ? hdim_q : nhead_k * hdim_q);
        const ck_tile::index_t stride_knew = (i_perm ? hdim_q : nhead_k * hdim_q);
        const ck_tile::index_t stride_v    = [&]() {
            if(is_v_rowmajor)
                return i_perm ? hdim_v : nhead_k * hdim_v;
            else
                return 0 < page_block_size ? (i_perm ? page_block_size : nhead_k * page_block_size)
                                              : (i_perm ? shape_seqlen_k : nhead_k * shape_seqlen_k);
        }();
        const ck_tile::index_t stride_vnew = [&]() {
            if(is_v_rowmajor)
                return i_perm ? hdim_v : nhead_k * hdim_v;
            else
                return i_perm ? seqlen_knew : nhead_k * seqlen_knew;
        }();
        const ck_tile::index_t stride_bias    = (i_perm ? max_seqlen_k : 1 * max_seqlen_k);
        const ck_tile::index_t stride_randval = (max_seqlen_k);
        const ck_tile::index_t stride_o_acc   = (hdim_v);
        const ck_tile::index_t stride_o       = (o_perm ? hdim_v : nhead * hdim_v);
        // setup nhead_stride_* arguments
        const ck_tile::index_t nhead_stride_q = (i_perm ? pack_gqa_seqlen_q_ * hdim_q : hdim_q);
        const ck_tile::index_t nhead_stride_k =
            (0 < page_block_size ? (i_perm ? page_block_size * hdim_q : hdim_q)
                                 : (i_perm ? shape_seqlen_k * hdim_q : hdim_q));
        const ck_tile::index_t nhead_stride_knew = (i_perm ? seqlen_knew * hdim_q : hdim_q);
        const ck_tile::index_t nhead_stride_v    = [&]() {
            if(is_v_rowmajor)
                return 0 < page_block_size ? (i_perm ? page_block_size * hdim_v : hdim_v)
                                              : (i_perm ? shape_seqlen_k * hdim_v : hdim_v);
            else
                return 0 < page_block_size ? (i_perm ? hdim_v * page_block_size : page_block_size)
                                              : (i_perm ? hdim_v * shape_seqlen_k : shape_seqlen_k);
        }();
        const ck_tile::index_t nhead_stride_vnew = [&]() {
            if(is_v_rowmajor)
                return i_perm ? seqlen_knew * hdim_v : hdim_v;
            else
                return i_perm ? hdim_v * seqlen_knew : seqlen_knew;
        }();
        const ck_tile::index_t nhead_stride_bias =
            (i_perm ? 0 * shape_seqlen_q * max_seqlen_k : 0 * max_seqlen_k);
        const ck_tile::index_t nhead_stride_randval = (pack_gqa_seqlen_q_ * max_seqlen_k);
        const ck_tile::index_t nhead_stride_lse     = pack_gqa_seqlen_q_;
        const ck_tile::index_t nhead_stride_lse_acc = (num_splits * pack_gqa_seqlen_q_);
        const ck_tile::index_t nhead_stride_o_acc   = (num_splits * pack_gqa_seqlen_q_ * hdim_v);
        const ck_tile::index_t nhead_stride_o = (o_perm ? pack_gqa_seqlen_q_ * hdim_v : hdim_v);
        const ck_tile::index_t nhead_stride_q_descale =
            (nhead / pack_gqa_nhead_) * num_block_scale_q;
        const ck_tile::index_t nhead_stride_k_descale = num_block_scale_kv;
        const ck_tile::index_t nhead_stride_v_descale = num_block_scale_kv;
        // setup batch_stride_* arguments
        const ck_tile::index_t batch_stride_q = (pack_gqa_nhead_ * pack_gqa_seqlen_q_ * hdim_q);
        const ck_tile::index_t batch_stride_k =
            (0 < page_block_size ? (nhead_k * page_block_size * hdim_q)
                                 : (nhead_k * shape_seqlen_k * hdim_q));
        const ck_tile::index_t batch_stride_knew = (nhead_k * seqlen_knew * hdim_q);
        const ck_tile::index_t batch_stride_v =
            (0 < page_block_size ? (nhead_k * hdim_v * page_block_size)
                                 : (nhead_k * hdim_v * shape_seqlen_k));
        const ck_tile::index_t batch_stride_vnew = (nhead_k * hdim_v * seqlen_knew);
        const ck_tile::index_t batch_stride_bias = (0 * nhead * shape_seqlen_q * max_seqlen_k);
        const ck_tile::index_t batch_stride_randval =
            (pack_gqa_nhead_ * pack_gqa_seqlen_q_ * max_seqlen_k);
        const ck_tile::index_t batch_stride_lse = (pack_gqa_nhead_ * pack_gqa_seqlen_q_);
        const ck_tile::index_t batch_stride_lse_acc =
            (pack_gqa_nhead_ * num_splits * pack_gqa_seqlen_q_);
        const ck_tile::index_t batch_stride_o_acc =
            (pack_gqa_nhead_ * num_splits * pack_gqa_seqlen_q_ * hdim_v);
        const ck_tile::index_t batch_stride_o = (pack_gqa_nhead_ * pack_gqa_seqlen_q_ * hdim_v);
        const ck_tile::index_t batch_stride_block_table = (max_num_page_blocks / batch);
        const ck_tile::index_t batch_stride_q_descale   = num_block_scale_q * nhead;
        const ck_tile::index_t batch_stride_k_descale   = num_block_scale_kv * nhead_k;
        const ck_tile::index_t batch_stride_v_descale   = num_block_scale_kv * nhead_k;
        // setup split_stride_* arguments (only used in split-kv kernel)
        const ck_tile::index_t split_stride_lse_acc = (pack_gqa_seqlen_q_);
        const ck_tile::index_t split_stride_o_acc   = (pack_gqa_seqlen_q_ * hdim_v);

        args.q_ptr = q_buf.GetDeviceBuffer();
        args.k_ptr = k_buf.GetDeviceBuffer();
        args.v_ptr = kv_shared ? k_buf.GetDeviceBuffer() : v_buf.GetDeviceBuffer();
        if(init_sink_value != 0)
            args.sink_ptr = sink_buf.GetDeviceBuffer();
        else
            args.sink_ptr = nullptr;
        args.batch    = batch;
        args.seqlen_q = pack_gqa_seqlen_q_; // unused in group mode, or packed seqlen
        args.hdim_q   = hdim_q;
        args.hdim_v   = hdim_v;
        args.nhead_q  = pack_gqa_nhead_;
        args.nhead_k  = nhead_k;
        if constexpr(std::is_same_v<fmha_fwd_args, std::decay_t<decltype(args)>>)
        {
            args.num_head_q_total     = pack_gqa_nhead_;
            args.head_start           = 0;
            args.selected_kernel_name = selected_kernel_name;
            args.max_logits_ptr = store_max_logits ? max_logits_buf.GetDeviceBuffer() : nullptr;
        }

        args.stride_q       = stride_q;
        args.stride_k       = stride_k;
        args.stride_v       = stride_v;
        args.nhead_stride_q = nhead_stride_q;
        args.nhead_stride_k = nhead_stride_k;
        args.nhead_stride_v = nhead_stride_v;
        args.batch_stride_q = batch_stride_q;
        args.batch_stride_k = batch_stride_k;
        args.batch_stride_v = batch_stride_v;

        if constexpr(std::is_same_v<fmha_fwd_appendkv_args, std::decay_t<decltype(args)>>)
        {
            args.knew_ptr    = knew_buf.GetDeviceBuffer();
            args.vnew_ptr    = vnew_buf.GetDeviceBuffer();
            args.seqlen_knew = seqlen_knew;

            args.seqlen_k_ptr = cache_seqlen_k_buf.GetDeviceBuffer();

            args.rotary_cos_ptr = (0 < rotary_dim ? rotary_cos_buf.GetDeviceBuffer() : nullptr);
            args.rotary_sin_ptr = (0 < rotary_dim ? rotary_sin_buf.GetDeviceBuffer() : nullptr);
            args.rotary_dim     = rotary_dim;
            args.has_mask       = (mask.type != mask_enum::no_mask);

            args.block_table_ptr =
                (0 < page_block_size ? block_table_buf.GetDeviceBuffer() : nullptr);
            args.batch_stride_block_table = batch_stride_block_table;
            args.page_block_size          = page_block_size;

            args.cache_batch_idx =
                (use_cache_batch_idx ? cache_batch_idx_buf.GetDeviceBuffer() : nullptr);

            args.stride_knew       = stride_knew;
            args.stride_vnew       = stride_vnew;
            args.nhead_stride_knew = nhead_stride_knew;
            args.nhead_stride_vnew = nhead_stride_vnew;
            args.batch_stride_knew = batch_stride_knew;
            args.batch_stride_vnew = batch_stride_vnew;
        }
        else // fmha_fwd_args or fmha_fwd_splitkv_args
        {
            args.bias_ptr = bias.type == bias_enum::alibi ? alibi_slope_buf.GetDeviceBuffer()
                                                          : bias_buf.GetDeviceBuffer();
            args.lse_ptr  = lse_buf.GetDeviceBuffer();
            args.o_ptr    = o_buf.GetDeviceBuffer();

            // Batch: per-sequence K; group: total physical K, a sched selector hint.
            args.seqlen_k     = shape_seqlen_k;
            args.max_seqlen_q = pack_gqa_seqlen_q_; // use packed seqlen for grid size

            args.scale_s = scale_s;

            args.logits_soft_cap = logits_soft_cap;

            args.stride_bias =
                (bias.type == bias_enum::alibi ? (bias.rank_info == 0 ? 0 : nhead) : stride_bias);
            args.stride_o          = stride_o;
            args.nhead_stride_bias = nhead_stride_bias;
            args.nhead_stride_lse  = nhead_stride_lse;
            args.nhead_stride_o    = nhead_stride_o;
            args.batch_stride_bias = batch_stride_bias;
            args.batch_stride_lse  = batch_stride_lse;
            args.batch_stride_o    = batch_stride_o;

            args.window_size_left  = mask.left;
            args.window_size_right = mask.right;
            args.sink_size         = mask.sink;
            args.mask_type         = static_cast<ck_tile::index_t>(mask.type);

            // quantization descales (the split-KV args take the same fields)
            if constexpr(std::is_same_v<fmha_fwd_args, std::decay_t<decltype(args)>> ||
                         std::is_same_v<fmha_fwd_splitkv_args, std::decay_t<decltype(args)>>)
            {
                if(qscale.type == quant_scale_enum::pertensor)
                {
                    args.q_descale_ptr = q_descale_buf.GetDeviceBuffer();
                    args.k_descale_ptr = k_descale_buf.GetDeviceBuffer();
                    args.v_descale_ptr = v_descale_buf.GetDeviceBuffer();
                }
                else if(qscale.type == quant_scale_enum::blockscale)
                {
                    args.q_descale_ptr =
                        reinterpret_cast<const float*>(q_descale_buf.GetDeviceBuffer());
                    args.k_descale_ptr =
                        reinterpret_cast<const float*>(k_descale_buf.GetDeviceBuffer());
                    args.v_descale_ptr =
                        reinterpret_cast<const float*>(v_descale_buf.GetDeviceBuffer());

                    args.block_scale_seqstart_q_ptr =
                        (mode == mode_enum::group ? block_scale_seqstart_q_buf.GetDeviceBuffer()
                                                  : nullptr);
                    args.block_scale_seqstart_k_ptr =
                        (mode == mode_enum::group ? block_scale_seqstart_k_buf.GetDeviceBuffer()
                                                  : nullptr);

                    args.nhead_stride_q_descale = nhead_stride_q_descale;
                    args.nhead_stride_k_descale = nhead_stride_k_descale;
                    args.nhead_stride_v_descale = nhead_stride_v_descale;

                    args.batch_stride_q_descale = batch_stride_q_descale;
                    args.batch_stride_k_descale = batch_stride_k_descale;
                    args.batch_stride_v_descale = batch_stride_v_descale;

                    args.block_scale_size_q  = block_scale_size_q_;
                    args.block_scale_size_kv = block_scale_size_kv_;
                }
                else if(qscale.type == quant_scale_enum::mx)
                {
                    args.q_descale_ptr = q_descale_buf.GetDeviceBuffer();
                    args.k_descale_ptr = k_descale_buf.GetDeviceBuffer();
                    args.v_descale_ptr = v_descale_buf.GetDeviceBuffer();

                    args.stride_q_descale = (i_perm ? hdim_q_scale : nhead * hdim_q_scale);
                    args.stride_k_descale = (i_perm ? hdim_q_scale : nhead_k * hdim_q_scale);
                    args.stride_v_descale =
                        (i_perm ? shape_seqlen_v_scale : nhead_k * shape_seqlen_v_scale);
                    args.nhead_stride_q_descale =
                        (i_perm ? shape_seqlen_q * hdim_q_scale : hdim_q_scale);
                    args.nhead_stride_k_descale =
                        (i_perm ? shape_seqlen_k * hdim_q_scale : hdim_q_scale);
                    args.nhead_stride_v_descale =
                        (i_perm ? hdim_v * shape_seqlen_v_scale : shape_seqlen_v_scale);
                    if(mode == mode_enum::group)
                    {
                        args.seqstart_v_scale_ptr = scale_seqstart_v_buf.GetDeviceBuffer();
                    }
                    else
                    {
                        args.batch_stride_q_descale = (nhead * shape_seqlen_q * hdim_q_scale);
                        args.batch_stride_k_descale = (nhead_k * shape_seqlen_k * hdim_q_scale);
                        args.batch_stride_v_descale = (nhead_k * hdim_v * shape_seqlen_v_scale);
                    }
                }
                else if(qscale.type == quant_scale_enum::perhead)
                {
                    args.q_descale_ptr =
                        reinterpret_cast<const float*>(q_descale_buf.GetDeviceBuffer());
                    args.k_descale_ptr =
                        reinterpret_cast<const float*>(k_descale_buf.GetDeviceBuffer());
                    args.v_descale_ptr =
                        reinterpret_cast<const float*>(v_descale_buf.GetDeviceBuffer());

                    args.nhead_stride_q_descale = 1;
                    args.nhead_stride_k_descale = 1;
                    args.nhead_stride_v_descale = 1;

                    args.batch_stride_q_descale = nhead;
                    args.batch_stride_k_descale = nhead_k;
                    args.batch_stride_v_descale = nhead_k;
                }
            }
            if constexpr(std::is_same_v<fmha_fwd_args, std::decay_t<decltype(args)>>)
            {
                // Fix group-mode tile selection: use the longest sequence length instead of
                // the total Q length, which incorrectly selected large tiles for short sequences.
                // (gfx125 too: the total sized its grid by the packed rows, batch times too many
                // workgroups, most empty)
                if(mode == mode_enum::group &&
                   (ck_tile::is_gfx11_supported() || ck_tile::is_gfx117_supported() ||
                    ck_tile::is_gfx120_supported() || ck_tile::is_gfx125_supported()))
                    args.max_seqlen_q = max_seqlen_q;

                args.rand_val_ptr = randval_buf.GetDeviceBuffer();

                args.stride_randval       = stride_randval;
                args.nhead_stride_randval = nhead_stride_randval;
                args.batch_stride_randval = batch_stride_randval;

                args.p_drop    = p_drop;
                args.s_randval = s_randval;
                if(drop_prefs)
                {
                    args.drop_seed_offset = std::make_pair(drop_seed_buf.GetDeviceBuffer(),
                                                           drop_offset_buf.GetDeviceBuffer());
                }
                else
                {
                    args.drop_seed_offset = std::make_pair(drop_seed, drop_offset);
                }

                // Sequence length and padding parameters (mode-specific)
                if(mode == mode_enum::group)
                {
                    // Group mode: use physical (padded) cumulative starts + logical per-sequence
                    // lengths

                    // Physical cumulative starts (including padding)
                    args.seqstart_q_ptr =
                        has_group_q_padding && !seqstart_q_with_padding_host.empty()
                            ? seqstart_q_padded_buf.GetDeviceBuffer()
                            : seqstart_q_buf.GetDeviceBuffer();
                    args.seqstart_k_ptr =
                        has_group_k_padding && !seqstart_k_with_padding_host.empty()
                            ? seqstart_k_padded_buf.GetDeviceBuffer()
                            : seqstart_k_buf.GetDeviceBuffer();

                    // Logical (unpadded) per-sequence lengths, used when padding is enabled
                    args.seqlen_q_ptr =
                        (has_group_q_padding && !seqstart_q_with_padding_host.empty())
                            ? seqlen_q_buf.GetDeviceBuffer()
                            : nullptr;
                    args.seqlen_k_ptr =
                        (has_group_k_padding && !seqstart_k_with_padding_host.empty())
                            ? seqlen_k_buf.GetDeviceBuffer()
                            : nullptr;
                    // Cumulative lengths not used in group mode
                    args.cu_seqlen_q_ptr = nullptr;
                    args.cu_seqlen_k_ptr = nullptr;
                    // XCD-locality hint: the longest lengths within 1/8 of the means, as the
                    // Python varlen API sets it
                    const auto near_mean = [&](const std::vector<ck_tile::index_t>& lens) {
                        const int64_t longest = *std::max_element(lens.begin(), lens.end());
                        const int64_t total = std::accumulate(lens.begin(), lens.end(), int64_t{0});
                        return 8 * longest * static_cast<int64_t>(lens.size()) <= 9 * total;
                    };
                    args.uniform_seqlens = near_mean(seqlen_qs) && near_mean(seqlen_ks);
                    args.max_seqlen_k    = *std::max_element(seqlen_ks.begin(), seqlen_ks.end());
                }
                else // mode == mode_enum::batch
                {
                    // Batch mode: use cumulative logical lengths for tail padding

                    // seqstart pointers not used in batch mode
                    args.seqstart_q_ptr = nullptr;
                    args.seqstart_k_ptr = nullptr;

                    // seqlen_q_ptr/seqlen_k_ptr not used in batch mode
                    args.seqlen_q_ptr = nullptr;
                    args.seqlen_k_ptr = nullptr;

                    // Cumulative logical lengths for effective length handling
                    args.cu_seqlen_q_ptr = has_batch_q_padding && !cuq_cum.empty()
                                               ? cu_seqlen_q_buf.GetDeviceBuffer()
                                               : nullptr;
                    args.cu_seqlen_k_ptr = has_batch_k_padding && !cukv_cum.empty()
                                               ? cu_seqlen_kv_buf.GetDeviceBuffer()
                                               : nullptr;
                }
            }
            else if constexpr(std::is_same_v<fmha_fwd_splitkv_args, std::decay_t<decltype(args)>>)
            {
                args.lse_acc_ptr = lse_acc_buf.GetDeviceBuffer();
                args.o_acc_ptr   = o_acc_buf.GetDeviceBuffer();

                args.block_table_ptr =
                    (0 < page_block_size ? block_table_buf.GetDeviceBuffer() : nullptr);
                args.batch_stride_block_table = batch_stride_block_table;
                args.page_block_size          = page_block_size;
                args.is_gappy = false; // use 'false' for flash-attention integration

                args.cache_batch_idx =
                    (use_cache_batch_idx ? cache_batch_idx_buf.GetDeviceBuffer() : nullptr);

                args.num_splits = num_splits;
                // the kernel reads each group's seqlen_q, so the grid and the head merging
                // choice need the longest one rather than the total
                if(mode == mode_enum::group)
                {
                    args.max_seqlen_q = max_seqlen_q;
                }

                args.stride_o_acc         = stride_o_acc;
                args.nhead_stride_lse_acc = nhead_stride_lse_acc;
                args.nhead_stride_o_acc   = nhead_stride_o_acc;
                args.batch_stride_lse_acc = batch_stride_lse_acc;
                args.batch_stride_o_acc   = batch_stride_o_acc;
                args.split_stride_lse_acc = split_stride_lse_acc;
                args.split_stride_o_acc   = split_stride_o_acc;

                args.seqstart_q_ptr =
                    (mode == mode_enum::group ? seqstart_q_buf.GetDeviceBuffer() : nullptr);
                args.seqstart_k_ptr =
                    (mode == mode_enum::group ? seqstart_k_buf.GetDeviceBuffer() : nullptr);
                args.seqlen_k_ptr =
                    ((mode == mode_enum::batch && use_kvcache) || 0 <= k_paddings_[0]
                         ? seqlen_k_buf.GetDeviceBuffer()
                         : nullptr);
            }
            else if constexpr(std::is_same_v<fmha_fwd_pagedkv_args, std::decay_t<decltype(args)>>)
            {
                args.block_table_ptr =
                    (0 < page_block_size ? block_table_buf.GetDeviceBuffer() : nullptr);
                args.batch_stride_block_table = batch_stride_block_table;
                args.page_block_size          = page_block_size;
                args.is_gappy = false; // use 'false' for flash-attention integration

                args.cache_batch_idx =
                    (use_cache_batch_idx ? cache_batch_idx_buf.GetDeviceBuffer() : nullptr);

                args.seqstart_q_ptr =
                    (mode == mode_enum::group ? seqstart_q_buf.GetDeviceBuffer() : nullptr);
                args.seqstart_k_ptr =
                    (mode == mode_enum::group ? seqstart_k_buf.GetDeviceBuffer() : nullptr);
                args.seqlen_k_ptr =
                    ((mode == mode_enum::batch && use_kvcache) || 0 <= k_paddings_[0]
                         ? seqlen_k_buf.GetDeviceBuffer()
                         : nullptr);
            }
            else if constexpr(std::is_same_v<fmha_batch_prefill_args, std::decay_t<decltype(args)>>)
            {
                // Fields already set by the outer else block above:
                //   bias_ptr, lse_ptr, o_ptr, seqlen_k, max_seqlen_q, scale_s,
                //   logits_soft_cap, stride_bias/o, nhead/batch stride for bias/lse/o,
                //   window_size_left/right, sink_size, mask_type.

                // scale_p/scale_o: batch_prefill-specific fields absent from fmha_fwd_args.
                args.scale_p = 1.f;
                args.scale_o = 1.f;

                // Dropout fields: the outer fmha_fwd_args branch sets these; set them here
                // for batch_prefill since it takes a separate inner branch.
                args.rand_val_ptr         = randval_buf.GetDeviceBuffer();
                args.stride_randval       = stride_randval;
                args.nhead_stride_randval = nhead_stride_randval;
                args.batch_stride_randval = batch_stride_randval;
                args.p_drop               = p_drop;
                args.s_randval            = s_randval;
                if(drop_prefs)
                    args.drop_seed_offset = std::make_pair(drop_seed_buf.GetDeviceBuffer(),
                                                           drop_offset_buf.GetDeviceBuffer());
                else
                    args.drop_seed_offset = std::make_pair(drop_seed, drop_offset);

                // Paged KV: LINEAR_LAYOUT + VLLM_BLOCK_TABLE_2D
                // block_table_buf: [batch, max_blocks_per_seq] of physical page ids
                // seqlen_k_buf: [batch] of per-batch seqlen_k values
                args.num_total_pages = max_num_page_blocks;
                args.page_block_size = page_block_size;
                args.kv_memory_layout =
                    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT;
                args.kv_lookup_table =
                    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D;
                args.kv_indptr                = nullptr;
                args.kv_page_indices          = block_table_buf.GetDeviceBuffer();
                args.kv_last_page_lens        = nullptr;
                args.seqlen_k_ptr             = seqlen_k_buf.GetDeviceBuffer();
                args.batch_stride_block_table = batch_stride_block_table;

                // group mode required: seqstart_q is prefix-sum of per-batch seqlen_q
                args.seqstart_q_ptr = seqstart_q_buf.GetDeviceBuffer();

                // batch_prefill LINEAR_LAYOUT strides for runner's K layout
                // [max_num_page_blocks, nhead_k, page_block_size, hdim]:
                //   stride_k       = hdim_q           (token stride within one head's page slice)
                //   nhead_stride_k = page_block_size * hdim_q  (head stride)
                //   batch_stride_k = nhead_k * page_block_size * hdim_q  (page stride, already set)
                args.stride_k       = hdim_q;
                args.nhead_stride_k = page_block_size * hdim_q;
                // V is row-major, same layout convention
                args.stride_v       = hdim_v;
                args.nhead_stride_v = page_block_size * hdim_v;

                // descale: not used for fp16/bf16
                args.q_descale_ptr                  = nullptr;
                args.k_descale_ptr                  = nullptr;
                args.v_descale_ptr                  = nullptr;
                args.nblock_stride_kv_block_descale = 0;
                args.nhead_stride_kv_block_descale  = 0;
            }
        }
    };

    auto run_appendkv = [&]([[maybe_unused]] const ck_tile::stream_config& sc) {
#if CK_TILE_FMHA_FWD_APPENDKV_API
        if(need_append_kvcache)
        {
            fmha_fwd_appendkv_traits fwd_appendkv_traits;
            init_traits(fwd_appendkv_traits);

            fmha_fwd_appendkv_args fwd_appendkv_args;
            init_args(fwd_appendkv_args);

            return fmha_fwd_appendkv(fwd_appendkv_traits, fwd_appendkv_args, sc);
        }
#endif
        return 0.0f;
    };
    const float appendkv_ave_time = run_appendkv(stream_config);
    if(appendkv_ave_time < 0.0f)
    {
        std::cout << ", not supported yet" << std::flush << std::endl;
        return fwd_result::no_instance;
    }

    // a split the heuristic chose that no split-KV instance takes, run whole instead (reported
    // with the time)
    bool split_ran_whole = false;
    auto run_fwd         = [&](const ck_tile::stream_config& sc) {
#if CK_TILE_FMHA_FWD_BATCH_PREFILL_API
        // batch_prefill: group mode + paged KV, tested against the same CPU reference
        if(1 == num_splits && use_kvcache && mode == mode_enum::group)
        {
            fmha_batch_prefill_traits bp_traits;
            init_traits(bp_traits);

            fmha_batch_prefill_args bp_args;
            init_args(bp_args);

            const float ave_time = fmha_batch_prefill(bp_traits, bp_args, sc);
            if(ave_time >= 0.0f)
                return ave_time;
        }
#endif // CK_TILE_FMHA_FWD_BATCH_PREFILL_API
#if CK_TILE_FMHA_FWD_PAGEDKV_API
        if(1 == num_splits && use_kvcache && !requires_splitkv_page_support)
        {
            fmha_fwd_pagedkv_traits fmha_pagedkv_traits;
            init_traits(fmha_pagedkv_traits);

            fmha_fwd_pagedkv_args fmha_pagedkv_args;
            init_args(fmha_pagedkv_args);

            const float ave_time = fmha_fwd_pagedkv(fmha_pagedkv_traits, fmha_pagedkv_args, sc);
#if CK_TILE_FMHA_FWD_SPLITKV_API
            // If there is no instance for these args, fallback to fmha_fwd_splitkv
            if(ave_time >= 0.0f)
                return ave_time;
#else
            return ave_time;
#endif
        }
#endif // CK_TILE_FMHA_FWD_PAGEDKV_API
#if CK_TILE_FMHA_FWD_SPLITKV_API
        if(1 < num_splits || use_kvcache)
        {
            fmha_fwd_splitkv_traits fmha_splitkv_traits;
            init_traits(fmha_splitkv_traits);

            fmha_fwd_splitkv_args fmha_splitkv_args;
            init_args(fmha_splitkv_args);

            const float t = fmha_fwd_splitkv(fmha_splitkv_traits, fmha_splitkv_args, sc);
            // a split the heuristic chose that no split-KV instance takes: run it whole
            if(0 <= t || !auto_num_splits || use_kvcache)
                return t;
            split_ran_whole = true;
        }
#endif // CK_TILE_FMHA_FWD_SPLITKV_API
        fmha_fwd_traits fmha_traits;
        init_traits(fmha_traits);

        fmha_fwd_args fmha_args;
        init_args(fmha_args);

        return fmha_fwd(fmha_traits, fmha_args, sc);
    };

    float fwd_ave_time = -1.0f;
#if CK_TILE_FMHA_ENABLE_HEAD_GROUPING
    const bool allow_head_grouping = !i_perm && !use_kvcache && (num_splits <= 1) &&
                                     !need_append_kvcache &&
                                     (mode == mode_enum::batch || mode == mode_enum::group);

    if(allow_head_grouping)
    {
        if(fmha_fwd_head_grouping::disabled_by_env())
        {
            if(fmha_fwd_head_grouping::log_enabled())
                std::cout << "[LLC Head Grouping] disabled by env" << std::endl;
        }
        else
        {
            const auto group_size_opt =
                fmha_fwd_head_grouping::get_head_group_size(nhead,
                                                            nhead_k,
                                                            batch,
                                                            max_seqlen_q,
                                                            max_seqlen_k,
                                                            hdim_q,
                                                            hdim_v,
                                                            sizeof(KDataType),
                                                            sizeof(VDataType));

            if(group_size_opt.has_value() && group_size_opt.value() < nhead)
            {
                if(fmha_fwd_head_grouping::log_enabled())
                {
                    const std::string arch = ck_tile::get_device_name();
                    const size_t llc_bytes = fmha_fwd_head_grouping::get_llc_cache_bytes(arch);
                    const ck_tile::index_t gqa_ratio = (nhead_k > 0 ? (nhead / nhead_k) : 1);
                    const ck_tile::index_t group_sz  = group_size_opt.value();
                    const ck_tile::index_t n_groups = ck_tile::integer_divide_ceil(nhead, group_sz);
                    std::cout << "[LLC Head Grouping] enabled" << std::endl;
                    std::cout << "[LLC Head Grouping] arch=" << (arch.empty() ? "unknown" : arch)
                              << " llc_mb=" << (llc_bytes / (1024ull * 1024ull))
                              << " nhead_q=" << nhead << " nhead_k=" << nhead_k
                              << " gqa_ratio=" << gqa_ratio << " group_size=" << group_sz
                              << " groups=" << n_groups << std::endl;
                }
                fmha_fwd_traits fmha_traits;
                init_traits(fmha_traits);

                fmha_fwd_args fmha_args;
                init_args(fmha_args);

                fwd_ave_time = fmha_fwd_head_grouping::run_fwd_head_grouped<QDataType,
                                                                            KDataType,
                                                                            VDataType,
                                                                            ODataType,
                                                                            BiasDataType,
                                                                            LSEDataType,
                                                                            RandValOutputDataType>(
                    stream_config,
                    fmha_traits,
                    fmha_args,
                    nhead,
                    nhead_k,
                    group_size_opt.value(),
                    qscale.type == quant_scale_enum::blockscale ||
                        qscale.type == quant_scale_enum::perhead,
                    [&](const auto& traits, auto& args, const auto& sc) {
                        return fmha_fwd(traits, args, sc);
                    });
            }
            else if(fmha_fwd_head_grouping::log_enabled())
            {
                std::cout << "[LLC Head Grouping] skipped (group_size not set or >= nhead)"
                          << std::endl;
            }
        }
    }
    else if(fmha_fwd_head_grouping::log_enabled())
    {
        std::cout << "[LLC Head Grouping] disabled by conditions/layout" << std::endl;
    }
#endif

    if(fwd_ave_time < 0.0f)
        fwd_ave_time = run_fwd(stream_config);
    if(split_ran_whole && 0.0f <= fwd_ave_time)
        std::cout << " (no split-KV instance: run with num_splits:1)";
    if(fwd_ave_time < 0.0f)
    {
        std::cout << ", not supported yet" << std::flush << std::endl;
        return fwd_result::no_instance;
    }

    const float ave_time   = appendkv_ave_time + fwd_ave_time;
    const float tflops     = static_cast<float>(flop) / 1.E9 / ave_time;
    const float gb_per_sec = num_byte / 1.E6 / ave_time;
    if(stream_config.time_kernel_)
    {
        std::cout << std::fixed << ", " << std::setprecision(3) << ave_time << " ms, "
                  << std::setprecision(2) << tflops << " TFlops, " << std::setprecision(2)
                  << gb_per_sec << " GB/s" << std::flush;
    }

    bool pass = true;
    if(do_validation == 0)
    {
        std::cout << std::flush << std::endl;
    }
    else if(do_validation == 2)
    {
        // NOTE: use gpu to do validation
        ck_tile::naive_attention_fwd_traits naive_t;
        naive_t.q_type     = data_type;
        naive_t.k_type     = data_type;
        naive_t.v_type     = data_type;
        naive_t.o_type     = data_type;
        naive_t.q_layout   = i_perm == 1 ? "bhsd" : "bshd";
        naive_t.k_layout   = i_perm == 1 ? "bhsd" : "bshd";
        naive_t.v_layout   = i_perm == 1 ? "bhsd" : "bshd";
        naive_t.o_layout   = o_perm == 1 ? "bhsd" : "bshd";
        naive_t.variation  = 0; // TODO?
        naive_t.quant_algo = 0;

        ck_tile::DeviceMem o_naive_buf(o_host.get_element_space_size_in_bytes());

        ck_tile::naive_attention_fwd_args naive_a;
        naive_a.q_ptr           = q_buf.GetDeviceBuffer();
        naive_a.k_ptr           = k_buf.GetDeviceBuffer();
        naive_a.v_ptr           = v_buf.GetDeviceBuffer();
        naive_a.o_ptr           = o_naive_buf.GetDeviceBuffer();
        naive_a.scale_s         = scale_s;
        naive_a.context_len_ptr = nullptr; // used when seqlen kv come from a pointer
        naive_a.page_table_ptr =
            nullptr; // [batch, num_blocks] seqlen_kv is in different block(paged attn)
        naive_a.hdim           = hdim_q;
        naive_a.hdim_v         = hdim_v; // could be cross-attn, where V and Q/K hdim are different
        naive_a.batch_q        = batch;
        naive_a.batch_kv       = batch;
        naive_a.batch_ratio_kv = 1; // batch_q / batch_kv
        naive_a.seqlen_q       = seqlen_qs[0];
        naive_a.seqlen_kv = seqlen_ks[0]; // if context_len_ptr is not nullptr, ignore this field
        naive_a.nhead_q   = nhead;
        naive_a.nhead_kv  = nhead_k;
        naive_a.nhead_ratio_kv = naive_a.nhead_q / naive_a.nhead_kv; // nhead_q / nhead_kv
        naive_a.page_size      = 0; // if paged, the seqlen-kv for each block

        ck_tile::stream_config naive_s{};

        naive_attention_fwd(naive_t, naive_a, naive_s);

        auto o_naive_ref = o_naive_buf.ToHost<ODataType>();
        o_buf.FromDevice(o_host.data()); // TODO: ugly

        auto [rtol_, atol_] = get_elimit<DataTypeConfig>(init_method);
        pass                = ck_tile::check_err(
            o_host, o_naive_ref, std::string("OUT Error: Incorrect results!"), rtol_, atol_);
        std::cout << ", valid:" << (pass ? "y" : "n") << std::flush << std::endl;
    }
    else
    {
#if CK_TILE_FMHA_FWD_APPENDKV_API
        // When rotary embedding is used, the appendkv kernel modifies the q tensor (multiple times
        // when time_kernel_ is set). We need to reset the q buffer and rerun all kernels.
        if(0 < rotary_dim && stream_config.time_kernel_)
        {
            const ck_tile::stream_config stream_config2{stream_config.stream_id_, false, 0};
            q_buf.ToDevice(q_host.data());
            run_appendkv(stream_config2);
            run_fwd(stream_config2);
        }
#endif
        o_buf.FromDevice(o_host.data());
        lse_buf.FromDevice(lse_host.data());
        max_logits_buf.FromDevice(max_logits_host.data());
        randval_buf.FromDevice(randval_host.data());

        constexpr bool supports_qscale = std::is_same_v<DataTypeConfig, FmhaFwdFp8> ||
                                         std::is_same_v<DataTypeConfig, FmhaFwdFp8Bf16>;

        float scale_s_host = scale_s;
        float scale_o_host = 1.0f;

        if constexpr(!is_mx)
        {
            if(qscale.type == quant_scale_enum::pertensor)
            {
                scale_s_host = scale_s * q_descale_host(0) * k_descale_host(0);
                scale_o_host = v_descale_host(0);
            }
        }

        auto p_compute_element_func = ck_tile::identity{};

        auto oacc_element_func = [&]() {
            if constexpr(supports_qscale)
                return ck_tile::scales{scale_o_host};
            else
                return ck_tile::identity{};
        }();

        float p_undrop = 1.0 - p_drop;
        uint8_t p_undrop_in_uint8_t =
            uint8_t(std::floor(p_undrop * std::numeric_limits<uint8_t>::max()));
        float rp_undrop = 1.0 / p_undrop;

        for(ck_tile::index_t wb = 0; wb < batch; ++wb)
        {
            ck_tile::index_t real_seqlen_q = seqstart_q_host[wb + 1] - seqstart_q_host[wb];
            ck_tile::index_t real_seqlen_k = seqstart_k_host[wb + 1] - seqstart_k_host[wb];
            if(mode == mode_enum::batch)
            {
                if(!cuq_cum.empty())
                {
                    real_seqlen_q = cuq_cum[wb + 1] - cuq_cum[wb];
                }
                if(!cukv_cum.empty())
                {
                    real_seqlen_k = cukv_cum[wb + 1] - cukv_cum[wb];
                }
            }

            // adjust matrix index according to the mode
            const ck_tile::index_t b_idx = (mode == mode_enum::batch ? wb : 0);
            const ck_tile::index_t cache_b_idx =
                (use_cache_batch_idx ? cache_batch_idx_host(b_idx) : b_idx);
            // Use physical offset if padding info is valid (not -1) and buffers are available
            const ck_tile::index_t query_offset =
                (mode == mode_enum::batch
                     ? 0
                     : ((seqstart_q_with_padding_host.empty() || seqlen_qpads[0] < 0)
                            ? seqstart_q_host[wb]
                            : seqstart_q_with_padding_host[wb]));
            const ck_tile::index_t key_offset =
                (mode == mode_enum::batch
                     ? 0
                     : ((seqstart_k_with_padding_host.empty() || seqlen_kpads[0] < 0)
                            ? seqstart_k_host[wb]
                            : seqstart_k_with_padding_host[wb]));

            ck_tile::HostTensor<QDataType> q_host_ref({nhead, real_seqlen_q, hdim_q});
            ck_tile::HostTensor<KDataType> k_host_ref({nhead, real_seqlen_k, hdim_q});
            ck_tile::HostTensor<VDataType> v_host_ref({nhead, hdim_v, real_seqlen_k});
            ck_tile::HostTensor<ODataType> o_host_ref({nhead, real_seqlen_q, hdim_v});

            ck_tile::HostTensor<SMPLComputeDataType> s_host_ref(
                {nhead, real_seqlen_q, real_seqlen_k});
            ck_tile::HostTensor<PDataType> p_host_ref({nhead, real_seqlen_q, real_seqlen_k});
            ck_tile::HostTensor<SMPLComputeDataType> lse_host_ref({nhead, real_seqlen_q});

            ck_tile::index_t nr = nhead / nhead_k;

            // clang-format off
            // permute
            if(i_perm) q_host_ref.ForEach([&](auto& self, auto i) { self(i) = q_host(b_idx, i[0], i[1] + query_offset, i[2]); });
            else       q_host_ref.ForEach([&](auto& self, auto i) { self(i) = q_host(b_idx, i[1] + query_offset, i[0], i[2]); });
                // clang-format on

#if CK_TILE_FMHA_FWD_APPENDKV_API
            // optionally apply RoPE to the q_host_ref
            if(0 < rotary_dim)
            {
                decltype(q_host_ref) q_host_ref_ro(q_host_ref.get_lengths());

                auto [rotary_cos_slice, rotary_sin_slice] = slice_rotary_cos_sin(
                    rotary_cos_host, rotary_sin_host, cache_seqlen_ks[wb], real_seqlen_q);

                ck_tile::reference_batched_rotary_position_embedding(
                    q_host_ref,
                    rotary_cos_slice,
                    rotary_sin_slice,
                    is_rotary_interleaved,
                    q_host_ref_ro,
                    /*use_1_row_sin_cos=*/mask.type == mask_enum::no_mask);

                q_host_ref.ForEach([&](auto& self, auto i) { self(i) = q_host_ref_ro(i); });
            }
#endif
#if CK_TILE_FMHA_FWD_SPLITKV_API || CK_TILE_FMHA_FWD_PAGEDKV_API || \
    CK_TILE_FMHA_FWD_BATCH_PREFILL_API
            if(0 < page_block_size)
            {
                // clang-format off
                if(i_perm) k_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_host(block_table_host(wb, i[1] / page_block_size), i[0] / nr, i[1] % page_block_size, i[2]); });
                else       k_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_host(block_table_host(wb, i[1] / page_block_size), i[1] % page_block_size, i[0] / nr, i[2]); });
                // clang-format on
            }
            else
#endif
            {
                // clang-format off
                if(i_perm) k_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_host(cache_b_idx, i[0] / nr, i[1] + key_offset, i[2]); });
                else       k_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_host(cache_b_idx, i[1] + key_offset, i[0] / nr, i[2]); });
                // clang-format on
            }

#if CK_TILE_FMHA_FWD_APPENDKV_API
            // copy Knew to the end of K
            if(0 < seqlen_knew)
            {
                ck_tile::HostTensor<KDataType> knew_host_ref({nhead, seqlen_knew, hdim_q});
                // clang-format off
                if(i_perm) knew_host_ref.ForEach([&](auto& self, auto i) { self(i) = knew_host(wb, i[0] / nr, i[1], i[2]); });
                else       knew_host_ref.ForEach([&](auto& self, auto i) { self(i) = knew_host(wb, i[1], i[0] / nr, i[2]); });
                // clang-format on

                // optionally apply RoPE to the knew_host_ref
                auto* real_knew_host_ref = &knew_host_ref;
                std::optional<decltype(knew_host_ref)> knew_host_ref_ro;
                if(0 < rotary_dim)
                {
                    knew_host_ref_ro.emplace(knew_host_ref.get_lengths());

                    auto [rotary_cos_slice, rotary_sin_slice] = slice_rotary_cos_sin(
                        rotary_cos_host, rotary_sin_host, cache_seqlen_ks[wb], seqlen_knew);

                    ck_tile::reference_batched_rotary_position_embedding(knew_host_ref,
                                                                         rotary_cos_slice,
                                                                         rotary_sin_slice,
                                                                         is_rotary_interleaved,
                                                                         knew_host_ref_ro.value());

                    real_knew_host_ref = &knew_host_ref_ro.value();
                }

                (*real_knew_host_ref).ForEach([&](auto& self, auto i) {
                    k_host_ref(i[0], i[1] + cache_seqlen_ks[wb], i[2]) = self(i);
                });
            }
#endif
#if CK_TILE_FMHA_FWD_SPLITKV_API || CK_TILE_FMHA_FWD_PAGEDKV_API || \
    CK_TILE_FMHA_FWD_BATCH_PREFILL_API
            if(0 < page_block_size)
            {
                if(is_v_rowmajor)
                {
                    // clang-format off
                    if(i_perm) v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(block_table_host(wb, i[2] / page_block_size), i[0] / nr, i[2] % page_block_size, i[1]); });
                    else       v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(block_table_host(wb, i[2] / page_block_size), i[2] % page_block_size, i[0] / nr, i[1]); });
                    // clang-format on
                }
                else
                {
                    // clang-format off
                    if(i_perm) v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(block_table_host(wb, i[2] / page_block_size), i[0] / nr, i[1], i[2] % page_block_size); });
                    else       v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(block_table_host(wb, i[2] / page_block_size), i[1], i[0] / nr, i[2] % page_block_size); });
                    // clang-format on
                }
            }
            else
#endif
            {
                if(is_v_rowmajor)
                {
                    // clang-format off
                    //                                v_host_ref: [nhead, hdim, seq], v_host: [b, h_k, s, d]
                    if(i_perm) v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(cache_b_idx, i[0] / nr, i[2] + key_offset, i[1]); });
                    //                                v_host_ref: [nhead, hdim, seq], v_host: [b, s, h_k, d]
                    else       v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(cache_b_idx, i[2] + key_offset, i[0] / nr, i[1]); });
                    // clang-format on
                }
                else
                {
                    // clang-format off
                    if(i_perm) v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(cache_b_idx, i[0] / nr, i[1], i[2] + key_offset); });
                    else       v_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_host(cache_b_idx, i[1], i[0] / nr, i[2] + key_offset); });
                    // clang-format on
                }
            }

#if CK_TILE_FMHA_FWD_APPENDKV_API
            // copy Vnew to the end of V
            if(0 < seqlen_knew)
            {
                ck_tile::HostTensor<VDataType> vnew_host_ref({nhead, hdim_v, seqlen_knew});
                if(is_v_rowmajor)
                {
                    // clang-format off
                    if(i_perm) vnew_host_ref.ForEach([&](auto& self, auto i) { self(i) = vnew_host(wb, i[0] / nr, i[2], i[1]); });
                    else       vnew_host_ref.ForEach([&](auto& self, auto i) { self(i) = vnew_host(wb, i[2], i[0] / nr, i[1]); });
                    // clang-format on
                }
                else
                {
                    // clang-format off
                    if(i_perm) vnew_host_ref.ForEach([&](auto& self, auto i) { self(i) = vnew_host(wb, i[0] / nr, i[1], i[2]); });
                    else       vnew_host_ref.ForEach([&](auto& self, auto i) { self(i) = vnew_host(wb, i[1], i[0] / nr, i[2]); });
                    // clang-format on
                }

                vnew_host_ref.ForEach([&](auto& self, auto i) {
                    v_host_ref(i[0], i[1], i[2] + cache_seqlen_ks[wb]) = self(i);
                });
            }
#endif

            // reference
            // Condition scale (P|V|)/l, in the same units as o_host_ref. Quantizing P
            // perturbs O by at most u_P times this, per element. Not saturated: it is a
            // magnitude bound, and clamping it would understate the tolerance.
            ck_tile::HostTensor<OaccDataType> absmag_ref(o_host_ref.get_lengths());
            bool have_absmag = false;
            auto abs_of_v    = [&] {
                auto t = v_host_ref;
                t.ForEach([&](auto& self, auto i) {
                    self(i) = ck_tile::type_convert<VDataType>(
                        std::abs(ck_tile::type_convert<float>(self(i))));
                });
                return t;
            };

            if constexpr(is_mx)
            {
                ck_tile::HostTensor<QScaleDataType> q_descale_host_ref(
                    {nhead, real_seqlen_q, hdim_q_scale});
                ck_tile::HostTensor<KScaleDataType> k_descale_host_ref(
                    {nhead, real_seqlen_k, hdim_q_scale});

                // clang-format off
                if(i_perm) q_descale_host_ref.ForEach([&](auto& self, auto i) { self(i) = q_descale_host(b_idx, i[0], i[1] + query_offset, i[2]); });
                else       q_descale_host_ref.ForEach([&](auto& self, auto i) { self(i) = q_descale_host(b_idx, i[1] + query_offset, i[0], i[2]); });
                // clang-format on

                // clang-format off
                if(i_perm) k_descale_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_descale_host(cache_b_idx, i[0] / nr, i[1] + key_offset, i[2]); });
                else       k_descale_host_ref.ForEach([&](auto& self, auto i) { self(i) = k_descale_host(cache_b_idx, i[1] + key_offset, i[0] / nr, i[2]); });
                // clang-format on

                auto q_host_ref2 = ck_tile::reference_batched_mx_descale<QDataType,
                                                                         QScaleDataType,
                                                                         SaccDataType,
                                                                         SaccDataType>(
                    q_host_ref, q_descale_host_ref, kQKScaleGranularity);
                auto k_host_ref2 = ck_tile::reference_batched_mx_descale<KDataType,
                                                                         KScaleDataType,
                                                                         SaccDataType,
                                                                         SaccDataType>(
                    k_host_ref, k_descale_host_ref, kQKScaleGranularity);

                ck_tile::reference_batched_gemm<SaccDataType,
                                                SaccDataType,
                                                SaccDataType,
                                                SMPLComputeDataType>(q_host_ref2,
                                                                     k_host_ref2,
                                                                     s_host_ref,
                                                                     ck_tile::identity{},
                                                                     ck_tile::identity{},
                                                                     ck_tile::scales(scale_s_host));
            }
            else if(qscale.type == quant_scale_enum::blockscale)
            {
                const ck_tile::index_t q_offset =
                    (mode == mode_enum::batch) ? 0 : block_scale_seqstart_q_host[wb];
                const ck_tile::index_t k_offset =
                    (mode == mode_enum::batch) ? 0 : block_scale_seqstart_k_host[wb];
                ck_tile::reference_batched_quant_gemm<QDataType,
                                                      KDataType,
                                                      SaccDataType,
                                                      SMPLComputeDataType>(
                    q_host_ref,
                    k_host_ref,
                    s_host_ref,
                    ck_tile::idx_identity{},
                    ck_tile::idx_identity{},
                    [&](auto idx, auto value) {
                        return value * scale_s *
                               q_descale_host(b_idx,
                                              std::get<0>(idx),
                                              q_offset + std::get<1>(idx) / block_scale_size_q_) *
                               k_descale_host(b_idx,
                                              std::get<0>(idx) / nr,
                                              k_offset + std::get<2>(idx) / block_scale_size_kv_);
                    });
            }
            else if(qscale.type == quant_scale_enum::perhead)
            {
                ck_tile::reference_batched_quant_gemm<QDataType,
                                                      KDataType,
                                                      SaccDataType,
                                                      SMPLComputeDataType>(
                    q_host_ref,
                    k_host_ref,
                    s_host_ref,
                    ck_tile::idx_identity{},
                    ck_tile::idx_identity{},
                    [&](auto idx, auto value) {
                        return value * scale_s * q_descale_host(wb, std::get<0>(idx)) *
                               k_descale_host(wb, std::get<0>(idx) / nr);
                    });
            }
            else
            {
                ck_tile::
                    reference_batched_gemm<QDataType, KDataType, SaccDataType, SMPLComputeDataType>(
                        q_host_ref,
                        k_host_ref,
                        s_host_ref,
                        ck_tile::identity{},
                        ck_tile::identity{},
                        ck_tile::scales(scale_s_host));
            }

            if(0.f < logits_soft_cap)
            {
                ck_tile::reference_unary_elementwise<SaccDataType, SaccDataType, SaccDataType>(
                    s_host_ref, s_host_ref, [logits_soft_cap](SaccDataType logits) {
                        return ck_tile::type_convert<SaccDataType>(
                            logits_soft_cap *
                            std::tanhf(ck_tile::type_convert<float>(logits / logits_soft_cap)));
                    });
            }

            if(bias.type == bias_enum::elementwise_bias)
            {
                // elementwise bias
                ck_tile::HostTensor<BiasDataType> bias_host_ref({1, real_seqlen_q, real_seqlen_k});
                // clang-format off
                if(i_perm) bias_host_ref.ForEach([&](auto& self, auto i) { self(i) = bias_host(0, 0, i[1] + query_offset, i[2]); });
                else       bias_host_ref.ForEach([&](auto& self, auto i) { self(i) = bias_host(0, i[1] + query_offset, 0, i[2]); });
                // clang-format on

                // broadcast from [1, real_seqlen_q, real_seqlen_k] to [nhead, real_seqlen_q,
                // real_seqlen_k]
                ck_tile::reference_batched_elementwise<SMPLComputeDataType,
                                                       BiasDataType,
                                                       SMPLComputeDataType,
                                                       SMPLComputeDataType>(
                    s_host_ref, bias_host_ref, s_host_ref);
            }
            else if(bias.type == bias_enum::alibi)
            {
                // alibi construct elementwise bias to verify
                auto alibi_host = [&]() {
                    if(mask.type != mask_enum::no_mask)
                    {
                        return ck_tile::make_alibi_from_lr_mask<SaccDataType, true>(
                            0,
                            mask.left,
                            mask.right,
                            real_seqlen_q,
                            real_seqlen_k,
                            static_cast<ck_tile::GenericAttentionMaskEnum>(mask.type));
                    }
                    else
                    {
                        return ck_tile::Alibi<SaccDataType, true>{
                            0, real_seqlen_q, real_seqlen_k, ck_tile::AlibiMode::FROM_BOTTOM_RIGHT};
                    }
                }();

                ck_tile::HostTensor<SaccDataType> alibi_bias_host_ref(
                    {nhead, real_seqlen_q, real_seqlen_k});
                auto i_b_slope = bias.rank_info == 0 ? 0 : wb;
                for(auto i_h = 0; i_h < nhead; i_h++)
                {
                    SaccDataType current_slope = alibi_slope_host(i_b_slope, i_h);
                    alibi_host.slope           = alibi_host.mode == ck_tile::AlibiMode::VERTICAL
                                                     ? current_slope
                                                     : -current_slope;
                    for(auto i_r = 0; i_r < real_seqlen_q; i_r++)
                    {
                        for(auto i_c = 0; i_c < real_seqlen_k; i_c++)
                        {
                            SaccDataType pixel = 0;
                            alibi_host.update(pixel, i_r, i_c);
                            alibi_bias_host_ref(i_h, i_r, i_c) = pixel;
                        }
                    }
                }
                // [nhead, real_seqlen_q, real_seqlen_k]
                ck_tile::reference_batched_elementwise<SMPLComputeDataType,
                                                       SaccDataType,
                                                       SMPLComputeDataType,
                                                       SMPLComputeDataType>(
                    s_host_ref, alibi_bias_host_ref, s_host_ref);
            }

            if(mask.type == mask_enum::no_mask)
            {
                ck_tile::reference_batched_masking<SaccDataType>(
                    s_host_ref, FmhaMasks::NoMask{real_seqlen_q, real_seqlen_k});
            }
            else if(mask.type == mask_enum::window_generic)
            {
                ck_tile::reference_batched_masking<SaccDataType>(
                    s_host_ref,
                    ck_tile::make_generic_attention_mask_from_lr_window<FmhaMasks::GenericMask>(
                        mask.left, mask.right, mask.sink, real_seqlen_q, real_seqlen_k));
            }
            else
            {
                // if left window size is negative, means causal
                // else means generic (for current batch)
                if(mask.left < 0)
                    ck_tile::reference_batched_masking<SaccDataType>(
                        s_host_ref,
                        ck_tile::make_generic_attention_mask_from_lr_window<FmhaMasks::CausalMask>(
                            mask.left,
                            mask.right,
                            mask.sink,
                            real_seqlen_q,
                            real_seqlen_k,
                            mask.type == mask_enum::mask_top_left));
                else
                    ck_tile::reference_batched_masking<SaccDataType>(
                        s_host_ref,
                        ck_tile::make_generic_attention_mask_from_lr_window<FmhaMasks::GenericMask>(
                            mask.left,
                            mask.right,
                            mask.sink,
                            real_seqlen_q,
                            real_seqlen_k,
                            mask.type == mask_enum::mask_top_left));
            }
            const ck_tile::HostTensor<SaccDataType> masked_s_host_ref = s_host_ref;
            // Softmax is kept in fp32 first, then narrowed to PDataType. The per-tensor path
            // below consumes the fp32 copy directly, see the comment at its GEMM call.
            ck_tile::HostTensor<SMPLComputeDataType> p_host_ref_f32(
                {nhead, real_seqlen_q, real_seqlen_k});
            if(init_sink_value != 0)
            {
                // Create extended tensor with sink token
                ck_tile::HostTensor<SMPLComputeDataType> s_with_sinks_ref(
                    {nhead, real_seqlen_q, real_seqlen_k + 1});

                // Copy original attention scores and append sink values
                copy_attention_scores_with_sink(
                    s_host_ref, sink_host, s_with_sinks_ref, nhead, real_seqlen_q, real_seqlen_k);

                // Compute softmax on extended tensor
                ck_tile::HostTensor<SMPLComputeDataType> p_extended(
                    {nhead, real_seqlen_q, real_seqlen_k + 1});

                if(lse)
                {
                    ck_tile::reference_batched_softmax<SMPLComputeDataType,
                                                       SMPLComputeDataType,
                                                       SMPLComputeDataType>(
                        s_with_sinks_ref, p_extended, p_compute_element_func, lse_host_ref);
                }
                else
                {
                    ck_tile::reference_batched_softmax<SMPLComputeDataType,
                                                       SMPLComputeDataType,
                                                       SMPLComputeDataType>(
                        s_with_sinks_ref, p_extended, p_compute_element_func);
                }

                // Extract only the original columns (exclude sink token column)
                p_host_ref_f32.ForEach(
                    [&](auto& self, auto idx) { self(idx) = p_extended(idx[0], idx[1], idx[2]); });
            }
            else
            {
                // No sink tokens - compute softmax directly
                if(lse)
                {
                    ck_tile::reference_batched_softmax<SMPLComputeDataType,
                                                       SMPLComputeDataType,
                                                       SMPLComputeDataType>(
                        s_host_ref, p_host_ref_f32, p_compute_element_func, lse_host_ref);
                }
                else
                {
                    ck_tile::reference_batched_softmax<SMPLComputeDataType,
                                                       SMPLComputeDataType,
                                                       SMPLComputeDataType>(
                        s_host_ref, p_host_ref_f32, p_compute_element_func);
                }
            }
            p_host_ref.ForEach([&](auto& self, auto idx) {
                self(idx) = ck_tile::type_convert<PDataType>(p_host_ref_f32(idx));
            });
            if(lse)
            {
                ck_tile::HostTensor<SMPLComputeDataType> lse_host_result({nhead, real_seqlen_q});
                if(pack_gqa_nhead != nhead)
                {
                    lse_host_result.ForEach([&](auto& self, auto idx) {
                        ck_tile::index_t packed_head = idx[0] / nhead_ratio;
                        ck_tile::index_t packed_seq =
                            (idx[0] % nhead_ratio) * real_seqlen_q + idx[1] + query_offset;
                        self(idx) = lse_host(b_idx, packed_head, packed_seq);
                    });
                }
                else
                {
                    lse_host_result.ForEach([&](auto& self, auto idx) {
                        self(idx) = lse_host(b_idx, idx[0], idx[1] + query_offset);
                    });
                }

                // Use smaller rtol/atol as LSE is computed and stored in fp32, so there is no
                // precision loss due to conversion
                bool cur_pass = ck_tile::check_err(lse_host_result,
                                                   lse_host_ref,
                                                   "LSE Error: Incorrect results!",
                                                   1e-4,
                                                   1e-4,
                                                   /* allow_infinity_ref = */ true);

                pass &= cur_pass;
                if(!cur_pass)
                {
                    std::cerr << "LSE mismatch found at batch: " << wb << std::endl
                              << "\tseqlen_q: " << real_seqlen_q << std::endl
                              << "\tseqlen_k: " << real_seqlen_k << std::endl
                              << "\tseqstart_q: " << seqstart_q_host << std::endl
                              << "\tseqstart_k: " << seqstart_k_host << std::endl;
                }
            }
            // Each row's largest fp32 P before dropout: an fp8 P's subnormal spacing, a floor
            // under its rounding, is a fixed fraction of it (see the OUT check).
            ck_tile::HostTensor<SMPLComputeDataType> p_row_max({nhead, real_seqlen_q});
            p_row_max.ForEach([&](auto& self, auto i) {
                SMPLComputeDataType m = 0;
                for(ck_tile::index_t k = 0; k < real_seqlen_k; ++k)
                    m = std::max(m, p_host_ref_f32(i[0], i[1], k));
                self(i) = m;
            });
            if(store_max_logits)
            {
                // reference: row max of the scaled, masked scores (masked = -inf, no sink)
                ck_tile::HostTensor<SMPLComputeDataType> max_logits_host_ref(
                    {nhead, real_seqlen_q});
                max_logits_host_ref.ForEach([&](auto& self, auto idx) {
                    auto max_logits_ref_row = -ck_tile::numeric<SMPLComputeDataType>::infinity();
                    for(ck_tile::index_t i_k = 0; i_k < real_seqlen_k; ++i_k)
                    {
                        max_logits_ref_row =
                            ck_tile::max(max_logits_ref_row,
                                         ck_tile::type_convert<SMPLComputeDataType>(
                                             masked_s_host_ref(idx[0], idx[1], i_k)));
                    }
                    self(idx) = max_logits_ref_row;
                });

                ck_tile::HostTensor<SMPLComputeDataType> max_logits_host_result(
                    {nhead, real_seqlen_q});
                if(pack_gqa_nhead != nhead)
                {
                    max_logits_host_result.ForEach([&](auto& self, auto idx) {
                        ck_tile::index_t packed_head = idx[0] / nhead_ratio;
                        ck_tile::index_t packed_seq =
                            (idx[0] % nhead_ratio) * real_seqlen_q + idx[1] + query_offset;
                        self(idx) = max_logits_host(b_idx, packed_head, packed_seq);
                    });
                }
                else
                {
                    max_logits_host_result.ForEach([&](auto& self, auto idx) {
                        self(idx) = max_logits_host(b_idx, idx[0], idx[1] + query_offset);
                    });
                }

                // fp32 in and out, like the LSE
                bool cur_pass = ck_tile::check_err(max_logits_host_result,
                                                   max_logits_host_ref,
                                                   "MAX LOGITS Error: Incorrect results!",
                                                   1e-4,
                                                   1e-4,
                                                   /* allow_infinity_ref = */ true);

                pass &= cur_pass;
                if(!cur_pass)
                {
                    std::cerr << "Max logits mismatch found at batch: " << wb << std::endl
                              << "\tseqlen_q: " << real_seqlen_q << std::endl
                              << "\tseqlen_k: " << real_seqlen_k << std::endl;
                }
            }
            if(p_drop > 0)
            {
                const bool is_pack_gqa_active = (pack_gqa_nhead != nhead);
                if(is_pack_gqa_active)
                {
                    const int nhead_ratio_local = nhead / nhead_k;
                    ck_tile::HostTensor<RandValOutputDataType> randval_packed_ref(
                        {pack_gqa_nhead, pack_gqa_seqlen_q, real_seqlen_k});
                    ck_tile::reference_batched_dropout_randval(
                        randval_packed_ref, wb, drop_seed, drop_offset);

                    ck_tile::HostTensor<RandValOutputDataType> randval_host_ref(
                        {nhead, real_seqlen_q, real_seqlen_k});
                    randval_host_ref.ForEach([&](auto& self, const auto& idx) {
                        ck_tile::index_t h           = idx[0];
                        ck_tile::index_t s           = idx[1];
                        ck_tile::index_t k           = idx[2];
                        ck_tile::index_t packed_head = h / nhead_ratio_local;
                        ck_tile::index_t packed_seq  = (h % nhead_ratio_local) * real_seqlen_q + s;
                        self(idx) = randval_packed_ref(packed_head, packed_seq, k);
                    });

                    ck_tile::reference_batched_dropout(
                        p_host_ref, randval_host_ref, p_undrop_in_uint8_t, rp_undrop);
                    // the quantized runs' fp32 P (see the qscale branches below)
                    ck_tile::reference_batched_dropout(
                        p_host_ref_f32, randval_host_ref, p_undrop_in_uint8_t, rp_undrop);

                    ck_tile::HostTensor<RandValOutputDataType> randval_host_result(
                        {pack_gqa_nhead, pack_gqa_seqlen_q, real_seqlen_k});
                    randval_host_result.ForEach([&](auto& self, const auto& idx) {
                        self(idx) = randval_host(b_idx, idx[0], idx[1] + query_offset, idx[2]);
                    });
                    bool cur_pass = ck_tile::check_err(randval_host_result,
                                                       randval_packed_ref,
                                                       "DROPOUT RANDVAL Error: Incorrect results!");
                    pass &= cur_pass;
                    if(!cur_pass)
                    {
                        break;
                    }
                }
                else
                {
                    ck_tile::HostTensor<RandValOutputDataType> randval_host_ref(
                        {nhead, real_seqlen_q, real_seqlen_k});
                    ck_tile::reference_batched_dropout_randval(
                        randval_host_ref, wb, drop_seed, drop_offset);
                    ck_tile::reference_batched_dropout(
                        p_host_ref, randval_host_ref, p_undrop_in_uint8_t, rp_undrop);
                    // the quantized runs' fp32 P (see the qscale branches below)
                    ck_tile::reference_batched_dropout(
                        p_host_ref_f32, randval_host_ref, p_undrop_in_uint8_t, rp_undrop);

                    ck_tile::HostTensor<RandValOutputDataType> randval_host_result(
                        {nhead, real_seqlen_q, real_seqlen_k});
                    randval_host_result.ForEach([&](auto& self, const auto& idx) {
                        self(idx) = randval_host(b_idx, idx[0], idx[1] + query_offset, idx[2]);
                    });
                    masked_s_host_ref.ForEach([&](const auto& self, const auto& idx) {
                        if(std::isinf(self(idx)))
                        {
                            randval_host_ref(idx)    = 0;
                            randval_host_result(idx) = 0;
                        }
                    });
                    bool cur_pass = ck_tile::check_err(randval_host_result,
                                                       randval_host_ref,
                                                       "DROPOUT RANDVAL Error: Incorrect results!");
                    pass &= cur_pass;
                    if(!cur_pass)
                    {
                        break;
                    }
                }
            }

            // P's floor: a quantized P below e4m3's normal range (2^-13 of the row's largest P,
            // e4m3 taken at 2^7 or more of its softmax value) rounds to its subnormal spacing,
            // 2^-16 of that P, which its relative rounding (u_p) does not cover: an error of at
            // most min(p, 2^-16 of the row's largest), times |V| for each kept key (dropout's
            // 1/(1 - p) included; floor_ref, in absmag_ref's units). Bounded by the row's tail
            // mass, it stays far under u_p * (P|V|) where the row keeps its largest P, and not
            // where dropout drops the large ones.
            ck_tile::HostTensor<SMPLComputeDataType> p_floor(p_host_ref_f32.get_lengths());
            {
                const float kept_scale = p_drop > 0 ? rp_undrop : 1.f;
                p_floor.ForEach([&](auto& self, auto i) {
                    const float p     = p_host_ref_f32(i);
                    const float p_max = p_row_max(i[0], i[1]);
                    self(i)           = p != 0 && p < std::ldexp(p_max, -13)
                                            ? std::min(p, std::ldexp(p_max, -16)) * kept_scale
                                            : 0;
                });
            }
            ck_tile::HostTensor<OaccDataType> floor_ref(o_host_ref.get_lengths());
            floor_ref.ForEach([](auto& self, auto i) { self(i) = 0; });
            if constexpr(is_mx)
            {
                const ck_tile::index_t real_seqlen_v_scale =
                    seqstart_v_scale_host[wb + 1] - seqstart_v_scale_host[wb];
                const ck_tile::index_t v_scale_offset =
                    mode == mode_enum::batch ? 0 : seqstart_v_scale_host[wb];

                ck_tile::HostTensor<VScaleDataType> v_descale_host_ref(
                    {nhead, hdim_v, real_seqlen_v_scale});

                // clang-format off
                if(i_perm) v_descale_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_descale_host(cache_b_idx, i[0] / nr, i[1], i[2] + v_scale_offset); });
                else       v_descale_host_ref.ForEach([&](auto& self, auto i) { self(i) = v_descale_host(cache_b_idx, i[1], i[0] / nr, i[2] + v_scale_offset); });
                // clang-format on

                auto v_host_ref2 = ck_tile::reference_batched_mx_descale<VDataType,
                                                                         VScaleDataType,
                                                                         OaccDataType,
                                                                         OaccDataType>(
                    v_host_ref, v_descale_host_ref, kVScaleGranularity);

                // P is not quantized and then dequantized here (PDataType = float).
                // On host softmax is computed for the whole row of S, while on device FA computes
                // softmax and quantizes it in blocks of N0 values. Quantization on host would make
                // reference results **less** precise than the device results for large seqlen_k!

                ck_tile::reference_batched_gemm<PDataType, OaccDataType, OaccDataType, ODataType>(
                    p_host_ref,
                    v_host_ref2,
                    o_host_ref,
                    ck_tile::identity{},
                    ck_tile::identity{},
                    oacc_element_func);
                // MX fp8: the device quantizes P to fp8 (per 32 keys, or at a fixed 2^7
                // offset): the same P|V| bound and floor as the fp8 scales' (see the OUT check).
                // MX fp4's P rounds far coarser than that floor: it keeps the stock check.
                if constexpr(!std::is_same_v<QDataType, ck_tile::pk_fp4_t>)
                {
                    auto v_abs = v_host_ref2;
                    v_abs.ForEach([](auto& self, auto i) { self(i) = std::abs(self(i)); });
                    ck_tile::
                        reference_batched_gemm<PDataType, OaccDataType, OaccDataType, OaccDataType>(
                            p_host_ref,
                            v_abs,
                            absmag_ref,
                            ck_tile::identity{},
                            ck_tile::identity{},
                            oacc_element_func);
                    ck_tile::reference_batched_gemm<SMPLComputeDataType,
                                                    OaccDataType,
                                                    OaccDataType,
                                                    OaccDataType>(p_floor,
                                                                  v_abs,
                                                                  floor_ref,
                                                                  ck_tile::identity{},
                                                                  ck_tile::identity{},
                                                                  oacc_element_func);
                    have_absmag = true;
                }
            }
            else if(qscale.type == quant_scale_enum::blockscale)
            {
                const ck_tile::index_t v_offset =
                    (mode == mode_enum::batch) ? 0 : block_scale_seqstart_k_host[wb];
                // fp32 P, for the reason spelled out in the pertensor branch below.
                ck_tile::reference_batched_quant_gemm<SMPLComputeDataType,
                                                      VDataType,
                                                      OaccDataType,
                                                      ODataType>(
                    p_host_ref_f32,
                    v_host_ref,
                    o_host_ref,
                    ck_tile::idx_identity{},
                    [&](auto idx, auto value) {
                        return ck_tile::type_convert<float>(value) *
                               v_descale_host(b_idx,
                                              std::get<0>(idx) / nr,
                                              v_offset + std::get<2>(idx) / block_scale_size_kv_);
                    },
                    ck_tile::idx_identity{});
                {
                    const auto v_abs = abs_of_v();
                    ck_tile::reference_batched_quant_gemm<SMPLComputeDataType,
                                                          VDataType,
                                                          OaccDataType,
                                                          OaccDataType>(
                        p_host_ref_f32,
                        v_abs,
                        absmag_ref,
                        ck_tile::idx_identity{},
                        [&](auto idx, auto value) {
                            return ck_tile::type_convert<float>(value) *
                                   v_descale_host(b_idx,
                                                  std::get<0>(idx) / nr,
                                                  v_offset +
                                                      std::get<2>(idx) / block_scale_size_kv_);
                        },
                        ck_tile::idx_identity{});
                    ck_tile::reference_batched_quant_gemm<SMPLComputeDataType,
                                                          VDataType,
                                                          OaccDataType,
                                                          OaccDataType>(
                        p_floor,
                        v_abs,
                        floor_ref,
                        ck_tile::idx_identity{},
                        [&](auto idx, auto value) {
                            return ck_tile::type_convert<float>(value) *
                                   v_descale_host(b_idx,
                                                  std::get<0>(idx) / nr,
                                                  v_offset +
                                                      std::get<2>(idx) / block_scale_size_kv_);
                        },
                        ck_tile::idx_identity{});
                    have_absmag = true;
                }
            }
            else if(qscale.type == quant_scale_enum::perhead)
            {
                // fp32 P, for the reason spelled out in the pertensor branch below.
                ck_tile::reference_batched_quant_gemm<SMPLComputeDataType,
                                                      VDataType,
                                                      OaccDataType,
                                                      ODataType>(
                    p_host_ref_f32,
                    v_host_ref,
                    o_host_ref,
                    ck_tile::idx_identity{},
                    ck_tile::idx_identity{},
                    [&](auto idx, auto value) {
                        return value * v_descale_host(wb, std::get<0>(idx) / nr);
                    });
                {
                    const auto v_abs = abs_of_v();
                    ck_tile::reference_batched_quant_gemm<SMPLComputeDataType,
                                                          VDataType,
                                                          OaccDataType,
                                                          OaccDataType>(
                        p_host_ref_f32,
                        v_abs,
                        absmag_ref,
                        ck_tile::idx_identity{},
                        ck_tile::idx_identity{},
                        [&](auto idx, auto value) {
                            return value * v_descale_host(wb, std::get<0>(idx) / nr);
                        });
                    ck_tile::reference_batched_quant_gemm<SMPLComputeDataType,
                                                          VDataType,
                                                          OaccDataType,
                                                          OaccDataType>(
                        p_floor,
                        v_abs,
                        floor_ref,
                        ck_tile::idx_identity{},
                        ck_tile::idx_identity{},
                        [&](auto idx, auto value) {
                            return value * v_descale_host(wb, std::get<0>(idx) / nr);
                        });
                    have_absmag = true;
                }
            }
            else if(qscale.type == quant_scale_enum::pertensor)
            {
                // Same reasoning as the mx branch above: quantizing P on the host makes the
                // reference *less* precise than the device. The kernel quantizes exp(s - m),
                // whose row maximum is 1 and therefore maps onto the top of the fp8 range,
                // while the host would quantize the already normalized softmax, whose maximum
                // is only 1/l of that range. The two land on different fp8 grid points, so with
                // a peaked softmax (narrow sliding window) their rounding disagrees by several
                // percent per weight and nothing averages it out.
                ck_tile::
                    reference_batched_gemm<SMPLComputeDataType, VDataType, OaccDataType, ODataType>(
                        p_host_ref_f32,
                        v_host_ref,
                        o_host_ref,
                        ck_tile::identity{},
                        ck_tile::identity{},
                        oacc_element_func);
                {
                    const auto v_abs = abs_of_v();
                    ck_tile::reference_batched_gemm<SMPLComputeDataType,
                                                    VDataType,
                                                    OaccDataType,
                                                    OaccDataType>(p_host_ref_f32,
                                                                  v_abs,
                                                                  absmag_ref,
                                                                  ck_tile::identity{},
                                                                  ck_tile::identity{},
                                                                  ck_tile::scales{scale_o_host});
                    ck_tile::reference_batched_gemm<SMPLComputeDataType,
                                                    VDataType,
                                                    OaccDataType,
                                                    OaccDataType>(p_floor,
                                                                  v_abs,
                                                                  floor_ref,
                                                                  ck_tile::identity{},
                                                                  ck_tile::identity{},
                                                                  ck_tile::scales{scale_o_host});
                    have_absmag = true;
                }
            }
            else
            {
                ck_tile::reference_batched_gemm<PDataType, VDataType, OaccDataType, ODataType>(
                    p_host_ref,
                    v_host_ref,
                    o_host_ref,
                    ck_tile::identity{},
                    ck_tile::identity{},
                    oacc_element_func);
                // No condition scale here: without a descale the reference itself
                // quantizes P, so both sides deviate from exact independently, and the
                // near-argmax softmax this path produces drives P subnormal. The
                // derived bound below models a quantized-descale path, so no_scale
                // keeps the original tolerance.
            }

            ck_tile::HostTensor<ODataType> o_host_result({nhead, real_seqlen_q, hdim_v});
            // clang-format off
            // permute
            if(pack_gqa_nhead != nhead)
            {
                // Pack-GQA: o_host uses packed layout, unpack for comparison
                o_host_result.ForEach([&](auto& self, auto idx) {
                    ck_tile::index_t packed_head = idx[0] / nhead_ratio;
                    ck_tile::index_t packed_seq = (idx[0] % nhead_ratio) * real_seqlen_q + idx[1] + query_offset;
                    self(idx) = o_host(b_idx, packed_head, packed_seq, idx[2]);
                });
            }
            else if(o_perm) o_host_result.ForEach([&](auto& self, auto idx) { self(idx) = o_host(b_idx, idx[0], idx[1] + query_offset, idx[2]); });
            else       o_host_result.ForEach([&](auto& self, auto idx) { self(idx) = o_host(b_idx, idx[1] + query_offset, idx[0], idx[2]); });
            // clang-format on
            // For the quantized paths two derived checks replace this one.
            auto stock_check = [&] {
                auto [rtol, atol] = get_elimit<DataTypeConfig>(init_method);
                return ck_tile::check_err(o_host_result,
                                          o_host_ref,
                                          std::string("OUT Error: Incorrect results!"),
                                          rtol,
                                          atol);
            };
            bool cur_pass = true;
            // the quantized P's bound (MX fp8's too, see its reference above)
            if constexpr(supports_qscale || is_mx)
            {
                if(!have_absmag)
                {
                    cur_pass = stock_check();
                }
                else
                {
                    // A full ULP rather than half: the device quantizes P against a per-32
                    // group scale and that scale is itself rounded, so P carries two
                    // roundings. The reference keeps P in fp32, so all of that error lands
                    // here. u_o likewise, since out and ref are both rounded to ODataType.
                    // (MX's reference P is fp32; its device P is of the inputs' fp8 type)
                    using PQuantType = std::conditional_t<is_mx, QDataType, PDataType>;
                    const double u_p = std::pow(2.0, -ck_tile::numeric_traits<PQuantType>::mant);
                    const double u_o = std::pow(2.0, -ck_tile::numeric_traits<ODataType>::mant);
                    // u_o * |r| is the ULP only while r is normal; subnormal spacing is fixed.
                    const double u_o_floor = u_o * static_cast<double>(ck_tile::type_convert<float>(
                                                       ck_tile::numeric<ODataType>::min()));

                    const ck_tile::index_t n_head = o_host_result.get_lengths()[0];
                    std::vector<double> num(n_head, 0.0), den(n_head, 0.0);
                    int over     = 0;
                    double worst = 0;
                    o_host_result.ForEach([&](auto& self, auto idx) {
                        const double o   = ck_tile::type_convert<float>(self(idx));
                        const double r   = ck_tile::type_convert<float>(o_host_ref(idx));
                        const double c   = std::abs(ck_tile::type_convert<float>(absmag_ref(idx)));
                        const double lim = u_p * c +
                                           std::abs(ck_tile::type_convert<float>(floor_ref(idx))) +
                                           std::max(u_o * std::abs(r), u_o_floor);
                        const double err = std::abs(o - r);
                        if(lim > 0 && err / lim > worst)
                            worst = err / lim;
                        // Negated so that a NaN, which compares false either way, is caught.
                        if(!(err <= lim))
                            ++over;
                        num[idx[0]] += (o - r) * r;
                        den[idx[0]] += r * r;
                    });
                    // The bound is blind to a systematic gain, which scales with |O| while
                    // the bound scales with (P|V|)/l >= |O|. alpha is (g - 1) exactly for a
                    // uniform gain. Taken per head, so that a fault confined to one head is
                    // not averaged away by the others.
                    double worst_alpha = 0;
                    for(ck_tile::index_t h = 0; h < n_head; ++h)
                    {
                        const double a = (den[h] > 0 ? num[h] / den[h] : 0.0);
                        if(!(std::abs(a) <= std::abs(worst_alpha)))
                            worst_alpha = a;
                    }
                    // P's rounding spans a whole row, so alpha averages unmasked rows, not points.
                    const double alpha_rows = static_cast<double>(
                        mask.type == mask_enum::no_mask ? real_seqlen_q
                                                        : std::min(real_seqlen_q, real_seqlen_k));
                    // The one policy constant. e4m3 flushes a row's smallest p, which sharpens
                    // the softmax and lifts O by a gain the rounding noise does not cover on long
                    // dense rows: gfx1250 fp8 per-tensor d128, 8192 x 8192, -init=3, 8 seeds,
                    // needed up to 2.07 (qr_tdm_fp8_sched) and 2.09 (qr_tdm_pingpong).
                    constexpr double alpha_k = 2.5;
                    // 1/12 is the variance of a half-ULP round-to-nearest.
                    // Dropout keeps 1 - p of a row's keys, whose P rounding averages over that
                    // fraction of the terms.
                    const double kept = p_drop > 0 ? 1.0 - p_drop : 1.0;
                    const double alpha_tol =
                        alpha_k * std::sqrt(u_p * u_p / (12 * alpha_rows * kept) +
                                            u_o * u_o / (12 * alpha_rows * hdim_v));
                    cur_pass = (over == 0) && (std::abs(worst_alpha) <= alpha_tol);
                    if(over != 0)
                        std::cerr << "OUT accuracy bound: " << over << " elements over, worst "
                                  << worst << "x" << std::endl;
                    if(!(std::abs(worst_alpha) <= alpha_tol))
                        std::cerr << "OUT systematic gain: per-head alpha " << worst_alpha
                                  << " exceeds " << alpha_tol << std::endl;
                }
            }
            else
            {
                cur_pass = stock_check();
            }
            pass &= cur_pass;
            if(!cur_pass)
            {
                std::cerr << "OUT mismatch found at batch: " << wb << std::endl
                          << "\tseqlen_q: " << real_seqlen_q << std::endl
                          << "\tseqlen_k: " << real_seqlen_k << std::endl
                          << "\tseqstart_q (logical): " << seqstart_q_host << std::endl
                          << "\tseqstart_q (physical): " << seqstart_q_with_padding_host
                          << std::endl
                          << "\tseqstart_k (logical): " << seqstart_k_host << std::endl
                          << "\tseqstart_k (physical): " << seqstart_k_with_padding_host
                          << std::endl
                          << "\tquery_offset used: " << query_offset << std::endl
                          << "\tkey_offset used: " << key_offset << std::endl;
            }

            if(!pass)
            {
                break;
            }
        }

        std::cout << ", valid:" << (pass ? "y" : "n") << std::flush << std::endl;
    }

    if(json)
    {
        const std::string qscale_name =
            (qscale.type == quant_scale_enum::no_scale        ? "no_scale"
             : qscale.type == quant_scale_enum::pertensor     ? "pertensor"
             : qscale.type == quant_scale_enum::blockscale    ? "blockscale"
             : qscale.type == quant_scale_enum::kv_blockscale ? "kv_blockscale"
             : qscale.type == quant_scale_enum::perhead       ? "perhead"
             : qscale.type == quant_scale_enum::mx            ? "mx"
                                                              : "unknown");
        dump_fmha_fwd_json_results(*json,
                                   data_type,
                                   mode == mode_enum::batch ? "batch" : "group",
                                   io_layout(i_perm, o_perm),
                                   batch,
                                   nhead,
                                   nhead_k,
                                   seqlen_qs[0],
                                   seqlen_ks[0],
                                   seqlen_kpads[0],
                                   hdim_q,
                                   hdim_v,
                                   scale_s,
                                   p_drop,
                                   lse,
                                   qscale_name,
                                   bias.type == bias_enum::elementwise_bias
                                       ? "elementwise_bias"
                                       : (bias.type == bias_enum::alibi ? "alibi" : "no_bias"),
                                   is_v_rowmajor ? "r" : "c",
                                   pass,
                                   ave_time,
                                   tflops,
                                   gb_per_sec);
    }

    return pass ? fwd_result::success : fwd_result::failure;
}
#if __clang_major__ >= 23
#pragma clang diagnostic pop
#endif
