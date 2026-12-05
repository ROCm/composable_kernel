// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gdpa_common.hpp"
#include "gdpa_fwd.hpp"

namespace ck_tile::gdpa::torch_api {

namespace {
hipStream_t current_stream()
{
#ifdef HIPIFY_V2
    return at::cuda::getCurrentCUDAStream().stream();
#else
    return at::cuda::getCurrentHIPStream().stream();
#endif
}
} // namespace

at::Tensor varlen_fwd(const at::Tensor& q,
                      const at::Tensor& k,
                      const at::Tensor& v,
                      const at::Tensor& cu_seqlens_q,
                      const at::Tensor& cu_seqlens_k,
                      int max_seqlen_q,
                      int max_seqlen_k,
                      float scale,
                      const std::string& activation,
                      std::optional<at::Tensor> out_,
                      bool fused_rms_norm,
                      bool fused_q_residual_add,
                      bool fused_layernorm,
                      std::optional<at::Tensor> rms_norm_weight,
                      std::optional<at::Tensor> layernorm_weight,
                      std::optional<at::Tensor> layernorm_bias,
                      std::optional<at::Tensor> residual,
                      float rms_norm_eps,
                      float layernorm_eps)
{
    TORCH_CHECK(activation == "fast_gelu", "activation must be fast_gelu, got ", activation);
    const auto q_dtype = q.scalar_type();
    TORCH_CHECK_NOT_IMPLEMENTED(q_dtype == at::ScalarType::Half ||
                                    q_dtype == at::ScalarType::BFloat16,
                                "CK Tile GDPA only supports fp16 and bf16 data types");
    TORCH_CHECK(k.scalar_type() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.scalar_type() == q_dtype, "query and value must have the same dtype");
    TORCH_CHECK(cu_seqlens_q.scalar_type() == at::ScalarType::Int,
                "cu_seqlens_q must have dtype int32");
    TORCH_CHECK(cu_seqlens_k.scalar_type() == at::ScalarType::Int,
                "cu_seqlens_k must have dtype int32");
    CK_TILE_GDPA_CHECK_DEVICE(q);
    CK_TILE_GDPA_CHECK_DEVICE(k);
    CK_TILE_GDPA_CHECK_DEVICE(v);
    CK_TILE_GDPA_CHECK_DEVICE(cu_seqlens_q);
    CK_TILE_GDPA_CHECK_DEVICE(cu_seqlens_k);
    TORCH_CHECK(k.device() == q.device() && v.device() == q.device() &&
                    cu_seqlens_q.device() == q.device() && cu_seqlens_k.device() == q.device(),
                "query, key, value and cu_seqlens must be on the same device");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
                "query, key and value must be three-dimensional");
    TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0, "max_seqlens must be nonnegative");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1,
                "Input tensor must have contiguous last dimension");
    TORCH_CHECK(cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(),
                "cu_seqlens must be contiguous");

    const int batch_size  = static_cast<int>(cu_seqlens_q.numel()) - 1;
    const int total_q     = static_cast<int>(q.size(0));
    const int total_k     = static_cast<int>(k.size(0));
    const int num_heads   = static_cast<int>(q.size(1));
    const int head_size   = static_cast<int>(q.size(2));
    const int num_heads_k = static_cast<int>(k.size(1));
    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    TORCH_CHECK(num_heads > 0 && num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must divide number of heads in query");
    CK_TILE_GDPA_CHECK_SHAPE(k, total_k, num_heads_k, head_size);
    CK_TILE_GDPA_CHECK_SHAPE(v, total_k, num_heads_k, head_size);
    CK_TILE_GDPA_CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
    CK_TILE_GDPA_CHECK_SHAPE(cu_seqlens_k, batch_size + 1);

    at::Tensor out;
    if(out_.has_value())
    {
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == q_dtype, "Output has an incorrect dtype");
        TORCH_CHECK(out.device() == q.device(), "Output must be on the same device as query");
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        CK_TILE_GDPA_CHECK_SHAPE(out, total_q, num_heads, head_size);
    }
    else
    {
        out = torch::empty({total_q, num_heads, head_size}, q.options());
    }

    // the fused norms' arguments: a value a column of a row (num_heads * head_size), the
    // residual a tensor of out's layout
    TORCH_CHECK(fused_rms_norm || (!fused_q_residual_add && !fused_layernorm &&
                                   !rms_norm_weight.has_value() && !residual.has_value()),
                "the Q residual, the layer norm, rms_norm_weight and residual come with "
                "fused_rms_norm");
    TORCH_CHECK(fused_layernorm || (!layernorm_weight.has_value() && !layernorm_bias.has_value()),
                "layernorm_weight and layernorm_bias come with fused_layernorm");
    const auto check_row_values = [&](const std::optional<at::Tensor>& t, const char* name) {
        if(!t.has_value())
            return;
        TORCH_CHECK(t->is_cuda() && t->device() == q.device() && t->scalar_type() == q_dtype &&
                        t->is_contiguous() && t->numel() == int64_t{num_heads} * head_size,
                    name,
                    " must be a contiguous tensor of num_heads * head_size values of query's "
                    "dtype on its device");
    };
    check_row_values(rms_norm_weight, "rms_norm_weight");
    check_row_values(layernorm_weight, "layernorm_weight");
    check_row_values(layernorm_bias, "layernorm_bias");
    if(residual.has_value())
    {
        TORCH_CHECK(residual->is_cuda() && residual->device() == q.device() &&
                        residual->scalar_type() == q_dtype && residual->is_contiguous() &&
                        residual->numel() == out.numel() && out.is_contiguous(),
                    "residual must be a contiguous tensor of the output's size and dtype on its "
                    "device (and the output contiguous)");
    }

    // Otherwise the kernel would be launched from cuda:0
    at::cuda::CUDAGuard device_guard{q.device()};
    if(total_q == 0)
        return out;
    if(max_seqlen_k == 0 && !fused_rms_norm)
    {
        out.zero_(); // no keys: act(.) of nothing
        return out;
    }

    gdpa_fwd_traits traits{head_size,
                           head_size,
                           q_dtype == at::ScalarType::Half ? "fp16" : "bf16",
                           true,
                           ck_tile::BlockAttentionActivationEnum::FAST_GELU};
    gdpa_fwd_args args{};
    args.q_ptr                  = q.data_ptr();
    args.k_ptr                  = k.data_ptr();
    args.v_ptr                  = v.data_ptr();
    args.o_ptr                  = out.data_ptr();
    args.seqstart_q_ptr         = cu_seqlens_q.data_ptr();
    args.seqstart_k_ptr         = cu_seqlens_k.data_ptr();
    args.seqlen_q               = total_q;
    args.seqlen_k               = total_k;
    args.batch                  = batch_size;
    args.max_seqlen_q           = max_seqlen_q;
    args.max_seqlen_k           = max_seqlen_k; // also the hint for the K/V-resident kernel
    args.hdim_q                 = head_size;
    args.hdim_v                 = head_size;
    args.nhead_q                = num_heads;
    args.nhead_k                = num_heads_k;
    args.scale_s                = scale;
    args.stride_q               = static_cast<ck_tile::index_t>(q.stride(0));
    args.stride_k               = static_cast<ck_tile::index_t>(k.stride(0));
    args.stride_v               = static_cast<ck_tile::index_t>(v.stride(0));
    args.stride_o               = static_cast<ck_tile::index_t>(out.stride(0));
    args.nhead_stride_q         = static_cast<ck_tile::index_t>(q.stride(1));
    args.nhead_stride_k         = static_cast<ck_tile::index_t>(k.stride(1));
    args.nhead_stride_v         = static_cast<ck_tile::index_t>(v.stride(1));
    args.nhead_stride_o         = static_cast<ck_tile::index_t>(out.stride(1));
    traits.fused_rms_norm       = fused_rms_norm;
    traits.fused_q_residual_add = fused_q_residual_add;
    traits.fused_layernorm      = fused_layernorm;
    const auto data_ptr         = [](const std::optional<at::Tensor>& t) -> const void* {
        return t.has_value() ? t->data_ptr() : nullptr;
    };
    args.rms_norm_weight_ptr  = data_ptr(rms_norm_weight);
    args.layernorm_weight_ptr = data_ptr(layernorm_weight);
    args.layernorm_bias_ptr   = data_ptr(layernorm_bias);
    args.norm_residual_ptr    = data_ptr(residual);
    args.rms_norm_eps         = rms_norm_eps;
    args.layernorm_eps        = layernorm_eps;

    const float t = gdpa_fwd(traits, args, ck_tile::stream_config{current_stream()});
    TORCH_CHECK_NOT_IMPLEMENTED(t >= 0,
                                "No GDPA forward kernel supports these arguments: dtype=",
                                traits.data_type,
                                ", head_size=",
                                head_size,
                                ", activation=",
                                activation,
                                ", num_heads=",
                                num_heads,
                                ", fused_rms_norm=",
                                fused_rms_norm);
    return out;
}

} // namespace ck_tile::gdpa::torch_api
