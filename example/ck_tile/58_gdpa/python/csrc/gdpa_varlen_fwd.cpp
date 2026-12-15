// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gdpa_common.hpp"
#include "gdpa_fwd.hpp"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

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
                      float layernorm_eps,
                      std::optional<at::Tensor> ad_to_request_offset,
                      std::optional<at::Tensor> output_offset,
                      bool broadcast_q,
                      bool use_start_end_offsets,
                      int total_num_objects,
                      float out_scale,
                      int window_size_left,
                      int window_size_right,
                      int mask_type,
                      std::vector<at::Tensor> q_encoding_params,
                      std::vector<at::Tensor> q_encoding_buckets,
                      std::optional<at::Tensor> attn_mask_records,
                      std::optional<at::Tensor> attn_mask_seqstart,
                      int attn_mask_ktiles,
                      std::optional<at::Tensor> context_lens,
                      int context_len,
                      bool context_causal,
                      bool target_self)
{
    // a name, or one a query head, comma-separated (ck_tile::AttentionActivationId's)
    std::vector<int32_t> activation_ids;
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
        std::istringstream list(activation);
        std::string name;
        while(std::getline(list, name, ','))
        {
            int32_t id = -1;
            for(int32_t i = 0; i < ck_tile::kAttentionActivationIds; ++i)
                if(name == names[i])
                    id = i;
            TORCH_CHECK(id >= 0, "activation must be a GDPA activation, got ", name);
            activation_ids.push_back(id);
        }
        TORCH_CHECK(!activation_ids.empty(), "activation must be a GDPA activation");
    }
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

    // (the offsets: batch + 1 starts, or with use_start_end_offsets a (start, end) pair a batch;
    // with broadcast_q the queries are one batch, taken by a batch a batch of keys; with
    // ad_to_request_offset a batch's keys are the key batch it names)
    const auto batches_of = [&](const at::Tensor& offsets) {
        const int n = static_cast<int>(offsets.numel());
        return use_start_end_offsets ? n / 2 : n - 1;
    };
    TORCH_CHECK(!use_start_end_offsets ||
                    (cu_seqlens_q.numel() % 2 == 0 && cu_seqlens_k.numel() % 2 == 0),
                "use_start_end_offsets: a (start, end) pair a batch");
    const int batch_size = batches_of(broadcast_q ? cu_seqlens_k : cu_seqlens_q);
    const bool mapped    = ad_to_request_offset.has_value() || output_offset.has_value() ||
                        broadcast_q || use_start_end_offsets;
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
    if(!mapped)
    {
        CK_TILE_GDPA_CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
        CK_TILE_GDPA_CHECK_SHAPE(cu_seqlens_k, batch_size + 1);
    }
    const auto check_batch_ints =
        [&](const std::optional<at::Tensor>& t, const char* name, int values) {
            if(!t.has_value())
                return;
            TORCH_CHECK(t->is_cuda() && t->device() == q.device() &&
                            t->scalar_type() == at::ScalarType::Int && t->is_contiguous() &&
                            t->numel() >= values,
                        name,
                        " must be a contiguous int32 tensor of a value a batch on query's device "
                        "(output_offset with use_start_end_offsets: a pair a batch)");
        };
    check_batch_ints(ad_to_request_offset, "ad_to_request_offset", batch_size);
    // (with use_start_end_offsets output_offset is laid out as the offsets are, a pair a
    // batch, of which the kernel reads the start: batch b's at 2 b)
    check_batch_ints(
        output_offset, "output_offset", use_start_end_offsets ? 2 * batch_size - 1 : batch_size);
    TORCH_CHECK(ad_to_request_offset.has_value() || batches_of(cu_seqlens_k) == batch_size,
                "key_offset must have the batches' keys");
    // the output's rows: the queries', or with broadcast_q the one batch's for every batch, or
    // with use_start_end_offsets total_num_objects
    int64_t out_rows = total_q;
    at::Tensor broadcast_offsets;
    if(broadcast_q)
    {
        const int len_q = cu_seqlens_q[1].item<int>() - cu_seqlens_q[0].item<int>();
        out_rows        = int64_t{batch_size} * len_q;
        if(!output_offset.has_value())
        {
            // batch b's rows from b * len_q (with use_start_end_offsets at 2 b, as the pairs)
            const int step = use_start_end_offsets ? 2 : 1;
            broadcast_offsets =
                at::arange(0, batch_size * step, at::TensorOptions().dtype(at::kInt))
                    .floor_divide_(step)
                    .mul_(len_q)
                    .to(q.device());
            output_offset = broadcast_offsets;
        }
    }
    if(use_start_end_offsets)
    {
        TORCH_CHECK(total_num_objects >= 0, "use_start_end_offsets takes total_num_objects");
        out_rows = total_num_objects;
    }

    at::Tensor out;
    if(out_.has_value())
    {
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == q_dtype, "Output has an incorrect dtype");
        TORCH_CHECK(out.device() == q.device(), "Output must be on the same device as query");
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        CK_TILE_GDPA_CHECK_SHAPE(out, out_rows, num_heads, head_size);
    }
    else
    {
        // The kernel writes the rows of the batches' queries up to max_seqlen_q a batch. Rows it
        // may leave out are 0: the rows no batch takes when the batches' rows are mapped, and the
        // queries past max_seqlen_q where the bound is known to cut some (more queries than
        // batches of max_seqlen_q; the batches' own lengths are on the device and not read here).
        const bool rows_left_out = mapped || int64_t{batch_size} * max_seqlen_q < total_q;
        out = rows_left_out ? torch::zeros({out_rows, num_heads, head_size}, q.options())
                            : torch::empty({out_rows, num_heads, head_size}, q.options());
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
    TORCH_CHECK(max_seqlen_q > 0, "max_seqlen_q must be positive where there are queries");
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
    TORCH_CHECK(activation_ids.size() == 1 || static_cast<int>(activation_ids.size()) == num_heads,
                "an activation a query head: ",
                num_heads,
                " ids, got ",
                activation_ids.size());
    gdpa_fwd_args args{};
    args.q_ptr          = q.data_ptr();
    args.k_ptr          = k.data_ptr();
    args.v_ptr          = v.data_ptr();
    args.o_ptr          = out.data_ptr();
    args.seqstart_q_ptr = cu_seqlens_q.data_ptr();
    args.seqstart_k_ptr = cu_seqlens_k.data_ptr();
    args.seqlen_q       = total_q;
    args.seqlen_k       = total_k;
    args.batch          = batch_size;
    args.max_seqlen_q   = max_seqlen_q;
    args.max_seqlen_k   = max_seqlen_k; // also the hint for the K/V-resident kernel
    args.hdim_q         = head_size;
    args.hdim_v         = head_size;
    args.nhead_q        = num_heads;
    args.nhead_k        = num_heads_k;
    args.scale_s        = scale;
    args.stride_q       = static_cast<ck_tile::index_t>(q.stride(0));
    args.stride_k       = static_cast<ck_tile::index_t>(k.stride(0));
    args.stride_v       = static_cast<ck_tile::index_t>(v.stride(0));
    args.stride_o       = static_cast<ck_tile::index_t>(out.stride(0));
    args.nhead_stride_q = static_cast<ck_tile::index_t>(q.stride(1));
    args.nhead_stride_k = static_cast<ck_tile::index_t>(k.stride(1));
    args.nhead_stride_v = static_cast<ck_tile::index_t>(v.stride(1));
    args.nhead_stride_o = static_cast<ck_tile::index_t>(out.stride(1));
    // (the kernels fuse the pre-norm block: the three options together)
    TORCH_CHECK_NOT_IMPLEMENTED(!fused_rms_norm || (fused_q_residual_add && fused_layernorm),
                                "No GDPA forward kernel fuses the RMS norm without the Q "
                                "residual and the layer norm");
    traits.fused_prenorm = fused_rms_norm;
    const auto data_ptr  = [](const std::optional<at::Tensor>& t) -> const void* {
        return t.has_value() ? t->data_ptr() : nullptr;
    };
    args.rms_norm_weight_ptr  = data_ptr(rms_norm_weight);
    args.layernorm_weight_ptr = data_ptr(layernorm_weight);
    args.layernorm_bias_ptr   = data_ptr(layernorm_bias);
    // (the block's residual is Q itself: the kernel keeps Q in LDS for it. Another tensor has
    // no kernel)
    TORCH_CHECK_NOT_IMPLEMENTED(!residual.has_value() || residual->data_ptr() == q.data_ptr(),
                                "No GDPA forward kernel adds a residual that is not q itself");
    args.prenorm_residual = residual.has_value();
    args.rms_norm_eps     = rms_norm_eps;
    args.layernorm_eps    = layernorm_eps;
    if(ad_to_request_offset.has_value())
    {
        args.kv_batch_ptr = static_cast<const int32_t*>(ad_to_request_offset->data_ptr());
        // (the key batches, from the offsets' shape: with fewer key batches than batches the
        // kernel takes the batches in a row on the same keys at once)
        args.key_batches = batches_of(cu_seqlens_k);
    }
    if(output_offset.has_value())
        args.seqstart_o_ptr = static_cast<const int32_t*>(output_offset->data_ptr());
    args.out_scale         = out_scale;
    args.mask_type         = mask_type;
    args.window_size_left  = window_size_left;
    args.window_size_right = window_size_right;
    args.seqstart_pairs    = use_start_end_offsets;
    args.broadcast_q       = broadcast_q;
    // (an activation a head: the kernel reads the ids from the device)
    at::Tensor head_activations;
    args.activation_id = activation_ids[0];
    if(activation_ids.size() > 1)
    {
        head_activations =
            at::tensor(activation_ids, at::TensorOptions().dtype(at::kInt)).to(q.device());
        args.head_activation_ptr = static_cast<const int32_t*>(head_activations.data_ptr());
    }
    // the Q encoding tables: [buckets, head_size] (every head) or [buckets, num_heads,
    // head_size], and an int32 bucket a query row
    TORCH_CHECK(q_encoding_params.size() == q_encoding_buckets.size() &&
                    q_encoding_params.size() <= gdpa_fwd_args::kQEncodings,
                "a Q encoding table comes with its buckets, at most ",
                int{gdpa_fwd_args::kQEncodings},
                " tables");
    for(std::size_t i = 0; i < q_encoding_params.size(); ++i)
    {
        const at::Tensor& params  = q_encoding_params[i];
        const at::Tensor& buckets = q_encoding_buckets[i];
        TORCH_CHECK(params.is_cuda() && params.device() == q.device() &&
                        params.scalar_type() == q_dtype && params.is_contiguous() &&
                        (params.dim() == 2 || (params.dim() == 3 && params.size(1) == num_heads)) &&
                        params.size(-1) == head_size && params.size(0) > 0,
                    "a Q encoding table must be a contiguous [buckets, head_size] or [buckets, "
                    "num_heads, head_size] tensor of query's dtype on its device");
        TORCH_CHECK(buckets.is_cuda() && buckets.device() == q.device() &&
                        buckets.scalar_type() == at::ScalarType::Int && buckets.is_contiguous() &&
                        buckets.numel() == total_q,
                    "a Q encoding table's buckets must be a contiguous int32 tensor of a bucket "
                    "a query row on query's device");
        args.q_encoding_ptr[i]        = params.data_ptr();
        args.q_encoding_bucket_ptr[i] = static_cast<const int32_t*>(buckets.data_ptr());
        args.q_encoding_stride[i] =
            static_cast<ck_tile::index_t>(params.dim() == 3 ? num_heads * head_size : head_size);
        args.q_encoding_nhead_stride[i] = params.dim() == 3 ? head_size : 0;
    }
    // the bit mask: whole records of 1 + 128 * attn_mask_ktiles words, and a first record a
    // batch (the kernel reads the records its batches' query tiles name: within the tensor is
    // the caller's part, as the offsets are)
    TORCH_CHECK(attn_mask_records.has_value() == attn_mask_seqstart.has_value(),
                "the attention mask's records come with each batch's first record");
    if(attn_mask_records.has_value())
    {
        const auto record = static_cast<int64_t>(gdpa_fwd_attn_mask_record_words(attn_mask_ktiles));
        TORCH_CHECK(attn_mask_ktiles > 0 && attn_mask_ktiles < 32768 &&
                        int64_t{max_seqlen_k} <= int64_t{32} * attn_mask_ktiles,
                    "the attention mask's records must hold max_seqlen_k keys");
        TORCH_CHECK(attn_mask_records->is_cuda() && attn_mask_records->device() == q.device() &&
                        attn_mask_records->scalar_type() == at::ScalarType::Int &&
                        attn_mask_records->is_contiguous() &&
                        attn_mask_records->numel() % record == 0,
                    "the attention mask's records must be a contiguous int32 tensor of whole "
                    "records on query's device");
        check_batch_ints(attn_mask_seqstart, "the attention mask's first records", batch_size);
        args.attn_mask_ptr          = static_cast<const uint32_t*>(attn_mask_records->data_ptr());
        args.attn_mask_seqstart_ptr = static_cast<const int32_t*>(attn_mask_seqstart->data_ptr());
        args.attn_mask_ktiles       = attn_mask_ktiles;
    }
    // the context / target mask: a context length a batch, or one for all
    check_batch_ints(context_lens, "context_lens", batch_size);
    if(context_lens.has_value())
        args.context_len_ptr = static_cast<const int32_t*>(context_lens->data_ptr());
    args.context_len    = context_len;
    args.context_causal = context_causal;
    args.target_self    = target_self;
    // (the fused norms on more than three heads: the kernel's scratch)
    at::Tensor norm_scratch;
    if(fused_rms_norm)
    {
        const auto floats =
            gdpa_fwd_norm_scratch_floats(num_heads, static_cast<std::size_t>(out_rows));
        if(floats > 0)
        {
            norm_scratch =
                at::empty({static_cast<int64_t>(floats)}, q.options().dtype(at::ScalarType::Float));
            args.norm_scratch_ptr = norm_scratch.data_ptr();
        }
    }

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
