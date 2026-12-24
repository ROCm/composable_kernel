// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "mha_fwd_head_grouping_utils.hpp"

#include "mask.hpp"

#include <optional>
#include <string>

namespace ck_tile::fmha::torch_api {

fmha_fwd_traits get_ck_fmha_varlen_fwd_traits(const mask_info& mask,
                                              std::string dtype,
                                              int head_size,
                                              bool has_dropout,
                                              bool has_lse,
                                              bool enable_alibi)
{
    return fmha_fwd_traits{head_size,
                           head_size,
                           dtype,
                           true,  // is_group_mode
                           true,  // is_v_rowmajor
                           false, // has_logits_soft_cap
                           mask.type,
                           enable_alibi ? bias_enum::alibi : bias_enum::no_bias,
                           has_lse,
                           has_dropout,
                           quant_scale_enum::no_scale}; // qscale_type
}

fmha_fwd_splitkv_traits get_ck_fmha_varlen_fwd_splitkv_traits(
    const mask_info& mask, std::string dtype, int head_size, bool has_lse, bool enable_alibi)
{
    return fmha_fwd_splitkv_traits{head_size,
                                   head_size,
                                   dtype,
                                   true,  // is_group_mode
                                   true,  // is_v_rowmajor
                                   false, // has_logits_soft_cap
                                   mask.type,
                                   enable_alibi ? bias_enum::alibi : bias_enum::no_bias,
                                   has_lse,
                                   false,  // do_fp8_static_quant
                                   false}; // has_sink
}

fmha_fwd_args get_ck_fmha_varlen_fwd_args(bool has_lse,
                                          bool has_dropout_randval,
                                          const mask_info& mask,
                                          // sizes
                                          const int b,
                                          const int max_seqlen_q,
                                          const int h,
                                          const int h_k,
                                          const int d,
                                          // device pointers
                                          const at::Tensor q,
                                          const at::Tensor k,
                                          const at::Tensor v,
                                          const at::Tensor seqlens_q,
                                          const at::Tensor seqlens_k,
                                          std::optional<at::Tensor>& alibi_slopes_,
                                          at::Tensor out,
                                          at::Tensor softmax_lse,
                                          at::Tensor dropout_randval,
                                          float softmax_scale,
                                          float p_dropout,
                                          std::pair<uint64_t*, uint64_t*> drop_seed_offset)
{
    // q: (total_q, nheads, d)
    // k: (total_k, nheads_k, d)
    // v: (total_k, nheads_k, d)
    // o: (total_q, nheads, d)

    // alibi_slopes:(batch, nheads) or (nhead)
    // lse: (nheads, total_q)
    // randval: (nheads, total_q, max_seqlen_k)

    ck_tile::index_t total_q = q.size(0);
    ck_tile::index_t total_k = k.size(0);

    ck_tile::index_t stride_q       = q.stride(0);
    ck_tile::index_t stride_k       = k.stride(0);
    ck_tile::index_t stride_v       = v.stride(0);
    ck_tile::index_t stride_o       = out.stride(0);
    ck_tile::index_t stride_randval = has_dropout_randval ? dropout_randval.stride(1) : 0;

    ck_tile::index_t nhead_stride_q       = q.stride(1);
    ck_tile::index_t nhead_stride_k       = k.stride(1);
    ck_tile::index_t nhead_stride_v       = v.stride(1);
    ck_tile::index_t nhead_stride_o       = out.stride(1);
    ck_tile::index_t nhead_stride_lse     = has_lse ? softmax_lse.stride(0) : 0;
    ck_tile::index_t nhead_stride_randval = has_dropout_randval ? dropout_randval.stride(0) : 0;

    ck_tile::index_t batch_stride_q       = 0;
    ck_tile::index_t batch_stride_k       = 0;
    ck_tile::index_t batch_stride_v       = 0;
    ck_tile::index_t batch_stride_o       = 0;
    ck_tile::index_t batch_stride_lse     = 0;
    ck_tile::index_t batch_stride_randval = 0;

    void* alibi_slopes_ptr               = nullptr;
    ck_tile::index_t stride_alibi_slopes = 0;

    if(alibi_slopes_.has_value())
    {
        auto alibi_slopes   = alibi_slopes_.value();
        alibi_slopes_ptr    = alibi_slopes.data_ptr();
        stride_alibi_slopes = alibi_slopes.dim() == 2 ? alibi_slopes.stride(0) : 0;
    }

    return fmha_fwd_args{nullptr, // selected_kernel_name
                         q.data_ptr(),
                         k.data_ptr(),
                         v.data_ptr(),
                         alibi_slopes_ptr, // bias
                         nullptr,          // q_descale_ptr
                         nullptr,          // k_descale_ptr
                         nullptr,          // v_descale_ptr
                         has_dropout_randval ? dropout_randval.data_ptr() : nullptr,
                         has_lse ? softmax_lse.data_ptr() : nullptr,
                         out.data_ptr(),
                         seqlens_q.data_ptr(), // seqstart_q_ptr
                         seqlens_k.data_ptr(), // seqstart_k_ptr
                         nullptr,              // seqlen_q_ptr
                         nullptr,              // seqlen_k_ptr
                         nullptr,              // cu_seqlen_q_ptr
                         nullptr,              // cu_seqlen_kv_ptr
                         nullptr,              // block_scale_seqstart_q_ptr
                         nullptr,              // block_scale_seqstart_k_ptr
                         nullptr,              // seqstart_v_scale_ptr
                         nullptr,              // sink_ptr
                         total_q,
                         total_k,
                         b,
                         max_seqlen_q,
                         d,             // hdim_q
                         d,             // hdim_v
                         h,             // nhead
                         h_k,           // nhead_k
                         0,             // num_head_q_total
                         0,             // head_start
                         softmax_scale, // scale_s
                         0.0f,          // logits_soft_cap
                         stride_q,
                         stride_k,
                         stride_v,
                         stride_alibi_slopes,
                         stride_randval,
                         stride_o,
                         0, // stride_q_descale
                         0, // stride_k_descale
                         0, // stride_v_descale
                         nhead_stride_q,
                         nhead_stride_k,
                         nhead_stride_v,
                         0, // nhead_stride_bias, FA without bias
                         nhead_stride_randval,
                         nhead_stride_lse,
                         nhead_stride_o,
                         0, // nhead_stride_q_descale
                         0, // nhead_stride_k_descale
                         0, // nhead_stride_v_descale
                         batch_stride_q,
                         batch_stride_k,
                         batch_stride_v,
                         0, // batch_stride_bias, FA without bias
                         batch_stride_randval,
                         batch_stride_lse,
                         batch_stride_o,
                         0, // batch_stride_q_descale
                         0, // batch_stride_k_descale
                         0, // batch_stride_v_descale
                         mask.left,
                         mask.right,
                         0, // sink_size
                         static_cast<ck_tile::index_t>(mask.type),
                         0, // min_seqlen_q
                         p_dropout,
                         has_dropout_randval,
                         drop_seed_offset,
                         0,  // block_scale_size_q
                         0}; // block_scale_size_kv
}

fmha_fwd_splitkv_args get_ck_fmha_varlen_fwd_splitkv_args(bool has_lse,
                                                          const mask_info& mask,
                                                          const int b,
                                                          const int max_seqlen_q,
                                                          const int h,
                                                          const int h_k,
                                                          const int d,
                                                          const int page_block_size,
                                                          const int num_splits,
                                                          float softmax_scale,
                                                          // device pointers
                                                          const at::Tensor q,
                                                          const at::Tensor k,
                                                          const at::Tensor v,
                                                          const at::Tensor seqlens_q,
                                                          const at::Tensor seqlens_k,
                                                          std::optional<at::Tensor>& block_table_,
                                                          std::optional<at::Tensor>& alibi_slopes_,
                                                          at::Tensor out,
                                                          at::Tensor lse,
                                                          at::Tensor lse_acc,
                                                          at::Tensor out_acc)
{
    // q: (total_q, nheads, d)
    // k: (num_blocks, page_block_size, num_heads_k, d)
    // v: (num_blocks, page_block_size, num_heads_k, d)
    // o: (total_q, nheads, d)

    // alibi_slopes:(batch_size, nheads) or (nhead)
    // lse: (nheads, total_q)
    // lse_acc: (nheads, split, total_q)
    // o_acc: (nheads, split, total_q, d)
    // block_table: (batch_size, max_num_blocks_per_seq)

    fmha_fwd_splitkv_args args;
    args.q_ptr       = q.data_ptr();
    args.k_ptr       = k.data_ptr();
    args.v_ptr       = v.data_ptr();
    args.bias_ptr    = nullptr;
    args.lse_acc_ptr = lse_acc.data_ptr();
    args.o_acc_ptr   = out_acc.data_ptr();
    args.lse_ptr     = nullptr;
    args.o_ptr       = out.data_ptr();
    args.sink_ptr    = nullptr;

    if(block_table_.has_value())
    {
        auto block_table              = block_table_.value();
        args.block_table_ptr          = block_table.data_ptr();
        args.batch_stride_block_table = block_table.stride(0);
        args.page_block_size          = page_block_size;
    }
    else
    {
        args.block_table_ptr          = nullptr;
        args.batch_stride_block_table = 0;
        args.page_block_size          = 0;
    }

    args.is_gappy        = false;
    args.cache_batch_idx = nullptr;

    args.seqstart_q_ptr = seqlens_q.data_ptr();
    args.seqstart_k_ptr = seqlens_k.data_ptr();
    args.seqlen_k_ptr   = nullptr;

    args.batch        = b;
    args.max_seqlen_q = max_seqlen_q;
    args.hdim_q       = d;
    args.hdim_v       = d;
    args.nhead_q      = h;
    args.nhead_k      = h_k;
    args.num_splits   = num_splits;

    args.scale_s = softmax_scale;
    args.scale_p = 1;
    args.scale_o = 1;

    args.batch_stride_q = 0;
    args.stride_q       = q.stride(0);
    args.nhead_stride_q = q.stride(1);

    args.batch_stride_k = k.stride(0);
    args.stride_k       = k.stride(1);
    args.nhead_stride_k = k.stride(2);

    args.batch_stride_v = v.stride(0);
    args.stride_v       = v.stride(1);
    args.nhead_stride_v = v.stride(2);

    args.batch_stride_o = 0;
    args.stride_o       = out.stride(0);
    args.nhead_stride_o = out.stride(1);

    args.batch_stride_bias = 0;
    args.stride_bias       = 0;
    args.nhead_stride_bias = 0;

    args.batch_stride_lse = 0;
    args.nhead_stride_lse = 0;

    args.batch_stride_lse_acc = 0;
    args.nhead_stride_lse_acc = lse_acc.stride(0);
    args.split_stride_lse_acc = lse_acc.stride(1);

    args.batch_stride_o_acc = 0;
    args.nhead_stride_o_acc = out_acc.stride(0);
    args.split_stride_o_acc = out_acc.stride(1);
    args.stride_o_acc       = out_acc.stride(2);

    if(has_lse)
    {
        args.lse_ptr          = lse.data_ptr();
        args.batch_stride_lse = 0;
        args.nhead_stride_lse = lse.stride(0);
    }

    if(alibi_slopes_.has_value())
    {
        auto alibi_slopes = alibi_slopes_.value();
        args.bias_ptr     = alibi_slopes.data_ptr();
        args.stride_bias  = alibi_slopes.dim() == 2 ? alibi_slopes.stride(0) : 0;
    }

    args.window_size_left  = mask.left;
    args.window_size_right = mask.right;
    args.sink_size         = 0;
    args.mask_type         = static_cast<ck_tile::index_t>(mask.type);

    return args;
}

std::vector<at::Tensor> mha_varlen_fwd(
    at::Tensor& q, // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
    const at::Tensor&
        k, // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x
           // page_block_size x num_heads_k x head_size if there's a block_table.
    const at::Tensor&
        v, // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x
           // page_block_size x num_heads_k x head_size if there's a block_table.
    std::optional<at::Tensor>&
        out_, // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
    const at::Tensor& cu_seqlens_q, // b+1
    const at::Tensor& cu_seqlens_k, // b+1
    std::optional<at::Tensor>& seqused_k,
    std::optional<const at::Tensor>& leftpad_k_, // batch_size
    std::optional<at::Tensor>& block_table_,     // batch_size x max_num_blocks_per_seq
    std::optional<at::Tensor>& alibi_slopes_,    // num_heads or b x num_heads
    int max_seqlen_q,
    const int max_seqlen_k,
    const float p_dropout,
    const float softmax_scale,
    const bool zero_tensors,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    const float softcap,
    const bool return_dropout_randval,
    std::optional<at::Generator> gen_,
    int num_splits_requested,
    std::optional<at::Tensor> q_descale_,
    std::optional<at::Tensor> k_descale_,
    std::optional<at::Tensor> v_descale_,
    std::string qscale,
    bool return_lse,
    std::string activation,
    bool broadcast_q,
    bool lse_log2,
    std::optional<bool>
        uniform_seqlens) // the batches' lengths about equal; unset: from max_seqlen_q/k
{
    TORCH_CHECK(softcap == 0.0f, "CK Tile FMHA Python bindings do not support softcap");
    TORCH_CHECK(!seqused_k.has_value(), "varlen attention does not support seqused_k");
    TORCH_CHECK(!leftpad_k_.has_value(), "varlen attention does not support leftpad_k");
    TORCH_CHECK(num_splits_requested == 0, "varlen attention does not support num_splits");
    // softmax, or GDPA: out = act(softmax_scale * q k^T) v, with no normalization and no LSE
    ck_tile::BlockAttentionActivationEnum activation_type;
    if(activation == "softmax")
        activation_type = ck_tile::BlockAttentionActivationEnum::SOFTMAX;
    else if(activation == "fast_gelu")
        activation_type = ck_tile::BlockAttentionActivationEnum::FAST_GELU;
    else
        TORCH_CHECK(false, "activation must be softmax or fast_gelu, got ", activation);
    const bool is_gdpa = activation_type != ck_tile::BlockAttentionActivationEnum::SOFTMAX;
    // GDPA is its own example and package now (example/ck_tile/58_gdpa, ck_tile_gdpa): this
    // package's kernels are softmax attention only
    TORCH_CHECK_NOT_IMPLEMENTED(
        !is_gdpa,
        "GDPA (activation ",
        activation,
        ") is ck_tile_gdpa's: gdpa_func, gdpa_varlen_func, gdpa_infer");
    auto q_dtype       = q.dtype();
    const bool is_fp8  = q.scalar_type() == at::ScalarType::Float8_e4m3fn ||
                        q.scalar_type() == at::ScalarType::Float8_e4m3fnuz;
    TORCH_CHECK_NOT_IMPLEMENTED(q_dtype == torch::kFloat16 || q_dtype == torch::kBFloat16 || is_fp8,
                                "CK Tile FMHA only supports fp16, bf16 and fp8 e4m3 data types");

    TORCH_CHECK(k.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_dtype, "query and value must have the same dtype");
    TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype int32");
    TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype int32");

    std::string q_dtype_str = is_fp8 ? "fp8bf16" : q_dtype == torch::kFloat16 ? "fp16" : "bf16";

    CK_TILE_FMHA_CHECK_DEVICE(q);
    CK_TILE_FMHA_CHECK_DEVICE(k);
    CK_TILE_FMHA_CHECK_DEVICE(v);
    CK_TILE_FMHA_CHECK_DEVICE(cu_seqlens_q);
    CK_TILE_FMHA_CHECK_DEVICE(cu_seqlens_k);

    TORCH_CHECK(k.device() == q.device() && v.device() == q.device() &&
                    cu_seqlens_q.device() == q.device() && cu_seqlens_k.device() == q.device(),
                "query, key, value and cu_seqlens must be on the same device");
    TORCH_CHECK(q.dim() == 3 && k.dim() == (block_table_.has_value() ? 4 : 3) && v.dim() == k.dim(),
                "query must be three-dimensional; key/value must match the attention layout");
    TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0, "max_seqlens must be nonnegative");

    at::Tensor block_table;
    const bool paged_KV = block_table_.has_value();
    if(paged_KV)
    {
        block_table = block_table_.value();
        CK_TILE_FMHA_CHECK_DEVICE(block_table);
        TORCH_CHECK(block_table.dtype() == torch::kInt32,
                    "block_table must have dtype torch.int32");
        TORCH_CHECK(block_table.stride(-1) == 1, "block_table must have contiguous last dimension");
    }

    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    CK_TILE_FMHA_CHECK_CONTIGUOUS(cu_seqlens_q);
    CK_TILE_FMHA_CHECK_CONTIGUOUS(cu_seqlens_k);

    const auto sizes = q.sizes();

    const int batch_size  = cu_seqlens_q.numel() - 1;
    int num_heads         = sizes[1];
    const int head_size   = sizes[2];
    const int num_heads_k = paged_KV ? k.size(2) : k.size(1);

    const int max_num_blocks_per_seq = !paged_KV ? 0 : block_table.size(1);
    const int num_blocks             = !paged_KV ? 0 : k.size(0);
    const int page_block_size        = !paged_KV ? 1 : k.size(1);
    TORCH_CHECK(!paged_KV || page_block_size % 128 == 0,
                "Paged KV cache block size must be divisible by 128");

    if(max_seqlen_q == 1 && !alibi_slopes_.has_value())
    {
        is_causal = false;
    } // causal=true is the same as causal=false in this case

    // TODO
    // Faster to transpose q from (b, 1, (nheads_kv ngroups), d) to (b, ngroups, nheads_kv, d) in
    // this case H/t Daniel Haziza

    // broadcast_q: q is one block of rows every batch attends; out has a block per batch, batch
    // b's at rows b * q_rows. cu_seqlens_q gives the batch size only: the kernel reads no
    // seqstart for Q.
    const int q_rows  = q.size(0);
    const int total_q = broadcast_q ? batch_size * q_rows : q_rows;
    if(broadcast_q)
    {
        TORCH_CHECK(max_seqlen_q == q_rows, "broadcast_q: max_seqlen_q must be q's rows");
        TORCH_CHECK(q_rows > 0, "broadcast_q: q has no rows");
        TORCH_CHECK_NOT_IMPLEMENTED(!block_table_.has_value() && !is_fp8 && qscale == "no_scale",
                                    "broadcast_q takes no paged KV or FP8");
    }

    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    detail::check_alibi(alibi_slopes_, q, batch_size, num_heads);
    TORCH_CHECK_NOT_IMPLEMENTED(head_size > 0 && head_size <= 256,
                                "CK only supports head dimension in [1, 256]");
    TORCH_CHECK_NOT_IMPLEMENTED(
        head_size % 8 == 0,
        "query, key, value, and out_ must have a head_size that is a multiple of 8");
    TORCH_CHECK(num_heads > 0 && num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must divide number of heads in query");

    const bool perhead           = qscale == "perhead";
    quant_scale_enum qscale_type = quant_scale_enum::no_scale;
    TORCH_CHECK(qscale == "no_scale" || qscale == "pertensor" || perhead,
                "Unsupported FP8 varlen qscale: ",
                qscale);
    if(is_fp8)
    {
        TORCH_CHECK_NOT_IMPLEMENTED(!paged_KV, "FP8 varlen attention does not support paged KV");
        TORCH_CHECK_NOT_IMPLEMENTED(p_dropout == 0.0f && !return_dropout_randval,
                                    "FP8 attention does not support dropout");
        TORCH_CHECK_NOT_IMPLEMENTED(!alibi_slopes_.has_value(),
                                    "FP8 attention does not support ALiBi");
        TORCH_CHECK_NOT_IMPLEMENTED(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
                                    "FP8 attention supports forward only");
        const std::string arch = at::cuda::getDeviceProperties(q.get_device())->gcnArchName;
        const bool use_fnuz    = arch.rfind("gfx94", 0) == 0;
        TORCH_CHECK(q.scalar_type() == (use_fnuz ? at::ScalarType::Float8_e4m3fnuz
                                                 : at::ScalarType::Float8_e4m3fn),
                    "FP8 dtype does not match the GPU: expected ",
                    use_fnuz ? "float8_e4m3fnuz" : "float8_e4m3fn");
        TORCH_CHECK_NOT_IMPLEMENTED(!perhead || arch.rfind("gfx1250", 0) == 0,
                                    "FP8 per-head attention requires gfx1250");
        qscale_type = perhead                 ? quant_scale_enum::perhead
                      : qscale == "pertensor" ? quant_scale_enum::pertensor
                                              : quant_scale_enum::no_scale;
        const auto check_descale =
            [&](const std::optional<at::Tensor>& descale, int heads, const char* name) {
                if(qscale_type == quant_scale_enum::no_scale)
                {
                    TORCH_CHECK(!descale.has_value(), "no_scale does not accept descales");
                    return;
                }
                TORCH_CHECK(descale.has_value(), name, " is required for FP8 attention");
                const auto& tensor = descale.value();
                TORCH_CHECK(
                    tensor.device() == q.device(), name, " must be on the same device as query");
                TORCH_CHECK(tensor.scalar_type() == at::ScalarType::Float,
                            name,
                            " must have dtype float32");
                TORCH_CHECK_NOT_IMPLEMENTED(!tensor.requires_grad(),
                                            "FP8 attention supports forward only");
                if(perhead)
                {
                    TORCH_CHECK(tensor.sizes() == torch::IntArrayRef({batch_size, heads}),
                                name,
                                " must have shape [batch_size, nheads]");
                }
                else
                {
                    TORCH_CHECK(tensor.numel() == 1, name, " must contain one scale");
                }
            };
        check_descale(q_descale_, num_heads, "q_descale");
        check_descale(k_descale_, num_heads_k, "k_descale");
        check_descale(v_descale_, num_heads_k, "v_descale");
    }
    else
    {
        TORCH_CHECK(!q_descale_.has_value() && !k_descale_.has_value() && !v_descale_.has_value() &&
                        qscale == "no_scale",
                    "descale is only supported for FP8 inputs");
    }

    const mask_info mask = detail::make_mask_info(
        is_causal, window_size_left, window_size_right, max_seqlen_q, max_seqlen_k);
    TORCH_CHECK_NOT_IMPLEMENTED(
        !is_gdpa || (!return_lse && p_dropout == 0.0f && mask.type == mask_enum::no_mask &&
                     !alibi_slopes_.has_value() && !block_table_.has_value() && !is_fp8 &&
                     qscale == "no_scale"),
        "GDPA (activation ",
        activation,
        ") takes no LSE, dropout, mask, ALiBi, paged KV, FP8 or quantization");

    CK_TILE_FMHA_CHECK_SHAPE(q, q_rows, num_heads, head_size);
    if(!paged_KV)
    {
        const int total_k = k.size(0);
        CK_TILE_FMHA_CHECK_SHAPE(k, total_k, num_heads_k, head_size);
        CK_TILE_FMHA_CHECK_SHAPE(v, total_k, num_heads_k, head_size);
    }
    else
    {
        CK_TILE_FMHA_CHECK_SHAPE(k, num_blocks, page_block_size, num_heads_k, head_size);
        CK_TILE_FMHA_CHECK_SHAPE(v, num_blocks, page_block_size, num_heads_k, head_size);
        CK_TILE_FMHA_CHECK_SHAPE(block_table, batch_size, max_num_blocks_per_seq);
    }

    CK_TILE_FMHA_CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
    CK_TILE_FMHA_CHECK_SHAPE(cu_seqlens_k, batch_size + 1);
    at::Tensor out;
    const auto out_dtype = is_fp8 ? at::ScalarType::BFloat16 : q.scalar_type();
    if(out_.has_value())
    {
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == out_dtype, "Output has an incorrect dtype");
        TORCH_CHECK(out.device() == q.device(), "Output must be on the same device as query");
        CK_TILE_FMHA_CHECK_DEVICE(out);
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        CK_TILE_FMHA_CHECK_SHAPE(out, total_q, num_heads, head_size);
    }
    else
    {
        out = torch::empty({total_q, num_heads, head_size}, q.options().dtype(out_dtype));
    }

    // Otherwise the kernel will be launched from cuda:0 device
    at::cuda::CUDAGuard device_guard{q.device()};
    auto stream = detail::current_stream();

    auto opts        = q.options();
    bool has_lse     = return_lse;
    bool has_dropout = p_dropout > 0.0f;
    if(has_dropout)
        TORCH_CHECK(!paged_KV, "Paged KV does not support dropout");

    at::Tensor softmax_lse;
    // TODO - check gradient, only training require lse
    softmax_lse = has_lse ? torch::empty({num_heads, total_q}, opts.dtype(torch::kFloat32))
                          : torch::empty({0}, opts.dtype(torch::kFloat32));

    at::Tensor p;
    if(return_dropout_randval)
    {
        TORCH_CHECK(has_dropout, "return_dropout_randval require p_dropout > 0");
        p = torch::empty({num_heads, total_q, max_seqlen_k}, opts.dtype(torch::kUInt8));
    }
    else
    {
        p = torch::empty({0}, opts);
    }

    if(zero_tensors)
    {
        out.zero_();
        softmax_lse.fill_(-std::numeric_limits<float>::infinity());
        if(return_dropout_randval)
        {
            p.zero_();
        }
    }

    int64_t counter_offset = batch_size * num_heads * ck_tile::get_warp_size();
    auto rng_state         = torch::empty({2}, opts.dtype(torch::kInt64));
    auto rng_state_ptr     = reinterpret_cast<uint64_t*>(rng_state.data_ptr());

    if(p_dropout > 0.0)
    {
        auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
            gen_, at::cuda::detail::getDefaultCUDAGenerator());
        detail::init_philox_state(gen, counter_offset, stream, rng_state_ptr);
    }

    if(max_seqlen_k > 0 && total_q > 0)
    {
        ck_tile::stream_config stream_config{stream};

        if(paged_KV)
        {
            int num_splits = 0;
            num_splits     = detail::override_num_splits_if_necessary(
                batch_size, num_heads, max_seqlen_q, head_size, 0, num_splits);
            TORCH_CHECK(num_splits > 0, "num_splits should greater than 0");
            TORCH_CHECK(num_splits <= 128, "num_splits greater than 128 is not supported");

            // split-KV partials, of the paged path only
            auto softmax_lse_accum =
                torch::empty({num_heads, num_splits, total_q}, opts.dtype(at::kFloat));
            auto out_accum =
                torch::empty({num_heads, num_splits, total_q, head_size}, opts.dtype(at::kFloat));

            auto traits = get_ck_fmha_varlen_fwd_splitkv_traits(
                mask, q_dtype_str, head_size, has_lse, alibi_slopes_.has_value());

            auto args = get_ck_fmha_varlen_fwd_splitkv_args(has_lse,
                                                            mask,
                                                            batch_size,
                                                            max_seqlen_q,
                                                            num_heads,
                                                            num_heads_k,
                                                            head_size,
                                                            page_block_size,
                                                            num_splits,
                                                            softmax_scale,
                                                            q,
                                                            k,
                                                            v,
                                                            cu_seqlens_q,
                                                            cu_seqlens_k,
                                                            block_table_,
                                                            alibi_slopes_,
                                                            out,
                                                            softmax_lse,
                                                            softmax_lse_accum,
                                                            out_accum);

            float t = fmha_fwd_splitkv(traits, args, stream_config);
            TORCH_CHECK_NOT_IMPLEMENTED(t >= 0, "invalid argument for fmha_fwd_splitkv");
            if(lse_log2 && has_lse)
                softmax_lse.mul_(M_LOG2E); // split-KV kernels store the natural log
        }
        else
        {
            auto drop_seed_offset = std::make_pair(rng_state_ptr, rng_state_ptr + 1);

            auto traits = get_ck_fmha_varlen_fwd_traits(
                mask, q_dtype_str, head_size, has_dropout, has_lse, alibi_slopes_.has_value());

            auto args = get_ck_fmha_varlen_fwd_args(has_lse,
                                                    return_dropout_randval,
                                                    mask,
                                                    batch_size,
                                                    max_seqlen_q,
                                                    num_heads,
                                                    num_heads_k,
                                                    head_size,
                                                    q,
                                                    k,
                                                    v,
                                                    cu_seqlens_q,
                                                    cu_seqlens_k,
                                                    alibi_slopes_,
                                                    out,
                                                    softmax_lse,
                                                    p,
                                                    softmax_scale,
                                                    p_dropout,
                                                    drop_seed_offset);

            traits.qscale_type = qscale_type;
            args.lse_log2      = lse_log2 && has_lse; // the LSE in base 2
            traits.activation  = activation_type;
            args.broadcast_q   = broadcast_q;
            args.seqlen_q      = total_q; // group mode: the rows of out, as without broadcast_q
            // the hint that the batches' lengths are about equal (XCD locality, the persistent
            // option's split of the batches by count): the caller's, or the longest query and key
            // lengths within 1/8 of the means, taken from the rows of q and k (the packed totals
            // the API's shapes promise; a broadcast Q block is every batch's). Callers whose
            // max_seqlen_k is a loose bound say it themselves.
            const auto near_mean = [&](int64_t max_len, int64_t rows) {
                return 8 * max_len * batch_size <= 9 * rows;
            };
            args.uniform_seqlens = uniform_seqlens.has_value()
                                       ? *uniform_seqlens
                                       : near_mean(max_seqlen_k, k.size(0)) &&
                                             (broadcast_q || near_mean(max_seqlen_q, q.size(0)));
            args.max_seqlen_k    = max_seqlen_k; // (GDPA with K and V resident: short batches)
            if(is_fp8 && qscale_type != quant_scale_enum::no_scale)
            {
                args.q_descale_ptr = q_descale_.value().data_ptr();
                args.k_descale_ptr = k_descale_.value().data_ptr();
                args.v_descale_ptr = v_descale_.value().data_ptr();
                if(perhead)
                {
                    args.nhead_stride_q_descale = q_descale_.value().stride(1);
                    args.nhead_stride_k_descale = k_descale_.value().stride(1);
                    args.nhead_stride_v_descale = v_descale_.value().stride(1);
                    args.batch_stride_q_descale = q_descale_.value().stride(0);
                    args.batch_stride_k_descale = k_descale_.value().stride(0);
                    args.batch_stride_v_descale = v_descale_.value().stride(0);
                }
            }

            const float t = detail::dispatch_lse_log2(args, softmax_lse, [&] {
                float r = detail::maybe_dispatch_head_grouped_fwd(
                    stream_config,
                    traits,
                    args,
                    num_heads,
                    num_heads_k,
                    batch_size,
                    max_seqlen_k,
                    head_size,
                    head_size,
                    k.element_size(),
                    v.element_size(),
                    q.scalar_type(),
                    [&](const auto& grouped_traits, auto& grouped_args, const auto& grouped_sc) {
                        return fmha_fwd(grouped_traits, grouped_args, grouped_sc);
                    });
                return r < 0.0f ? fmha_fwd(traits, args, stream_config) : r;
            });
            TORCH_CHECK_NOT_IMPLEMENTED(
                t >= 0,
                "No FMHA variable-length forward kernel supports these arguments: dtype=",
                q_dtype_str,
                ", head_size=",
                head_size,
                ", qscale=",
                qscale,
                ", return_lse=",
                return_lse,
                ", activation=",
                activation);
        }
    }
    else
    {
        // If seqlen_k == 0, then we have an empty tensor. We need to set the output to 0.
        out.zero_();
        softmax_lse.fill_(std::numeric_limits<float>::infinity());
    }

    return {out, softmax_lse, p, rng_state};
}

} // namespace ck_tile::fmha::torch_api
