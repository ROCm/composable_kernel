// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// torch/python.h and these instead of torch/extension.h: the bindings need few torch headers
#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <optional>
#include <string>

#define CK_TILE_GDPA_CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CK_TILE_GDPA_CHECK_SHAPE(x, ...)                        \
    TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), \
                #x " must have shape (" #__VA_ARGS__ ")")

namespace ck_tile::gdpa::torch_api {

// out = act(scale * q k^T) v per batch and head over jagged batches (group mode); out, when
// given, is written and returned.
at::Tensor varlen_fwd(const at::Tensor& q,            // total_q x num_heads x head_size
                      const at::Tensor& k,            // total_k x num_heads_k x head_size
                      const at::Tensor& v,            // total_k x num_heads_k x head_size
                      const at::Tensor& cu_seqlens_q, // batch_size + 1
                      const at::Tensor& cu_seqlens_k, // batch_size + 1
                      int max_seqlen_q,
                      int max_seqlen_k,
                      float scale,
                      const std::string& activation,
                      std::optional<at::Tensor> out_, // total_q x num_heads x head_size
                      // the fused norms (gdpa_fwd_traits / gdpa_fwd_args): weights and bias of
                      // num_heads * head_size values, residual of out's shape
                      bool fused_rms_norm,
                      bool fused_q_residual_add,
                      bool fused_layernorm,
                      std::optional<at::Tensor> rms_norm_weight,
                      std::optional<at::Tensor> layernorm_weight,
                      std::optional<at::Tensor> layernorm_bias,
                      std::optional<at::Tensor> residual,
                      float rms_norm_eps,
                      float layernorm_eps,
                      // which rows a batch's queries, keys and output are (gdpa_fwd_args)
                      std::optional<at::Tensor> ad_to_request_offset = std::nullopt,
                      std::optional<at::Tensor> output_offset        = std::nullopt,
                      bool broadcast_q                               = false,
                      bool use_start_end_offsets                     = false,
                      int total_num_objects                          = -1,
                      // P = act(scale * S) * out_scale
                      float out_scale = 1.f,
                      // the mask (gdpa_fwd_args): bounds below 0 are none
                      int window_size_left  = -1,
                      int window_size_right = -1,
                      int mask_type         = 0,
                      // Q encoding tables (gdpa_fwd_args; with the fused norms the block's q
                      // is the encoded one, its residual too): table i is
                      // [buckets, head_size] or [buckets, num_heads, head_size] of query's
                      // dtype, q_encoding_buckets[i] an int32 bucket a query row
                      std::vector<at::Tensor> q_encoding_params  = {},
                      std::vector<at::Tensor> q_encoding_buckets = {},
                      // the bit mask of (query, key) pairs (gdpa_fwd_args::attn_mask_ptr): its
                      // records (int32 words), each batch's first record (int32 a batch) and
                      // the key tiles a record holds
                      std::optional<at::Tensor> attn_mask_records  = std::nullopt,
                      std::optional<at::Tensor> attn_mask_seqstart = std::nullopt,
                      int attn_mask_ktiles                         = 0,
                      // the context / target mask (gdpa_fwd_args::context_len): a context
                      // length a batch (int32), or one for every batch (below 0: no such mask)
                      std::optional<at::Tensor> context_lens = std::nullopt,
                      int context_len                        = -1,
                      bool context_causal                    = false,
                      bool target_self                       = false);

} // namespace ck_tile::gdpa::torch_api
