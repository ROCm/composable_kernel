// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gdpa_common.hpp"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "CK Tile GDPA PyTorch bindings";
    m.def("varlen_fwd",
          &ck_tile::gdpa::torch_api::varlen_fwd,
          "GDPA forward over jagged batches (group mode)",
          pybind11::arg("q"),
          pybind11::arg("k"),
          pybind11::arg("v"),
          pybind11::arg("cu_seqlens_q"),
          pybind11::arg("cu_seqlens_k"),
          pybind11::arg("max_seqlen_q"),
          pybind11::arg("max_seqlen_k"),
          pybind11::arg("scale"),
          pybind11::arg("activation"),
          pybind11::arg("out")                   = pybind11::none(),
          pybind11::arg("fused_rms_norm")        = false,
          pybind11::arg("fused_q_residual_add")  = false,
          pybind11::arg("fused_layernorm")       = false,
          pybind11::arg("rms_norm_weight")       = pybind11::none(),
          pybind11::arg("layernorm_weight")      = pybind11::none(),
          pybind11::arg("layernorm_bias")        = pybind11::none(),
          pybind11::arg("residual")              = pybind11::none(),
          pybind11::arg("rms_norm_eps")          = 1e-5f,
          pybind11::arg("layernorm_eps")         = 1e-5f,
          pybind11::arg("ad_to_request_offset")  = pybind11::none(),
          pybind11::arg("output_offset")         = pybind11::none(),
          pybind11::arg("broadcast_q")           = false,
          pybind11::arg("use_start_end_offsets") = false,
          pybind11::arg("total_num_objects")     = -1,
          pybind11::arg("out_scale")             = 1.f,
          pybind11::arg("window_size_left")      = -1,
          pybind11::arg("window_size_right")     = -1,
          pybind11::arg("mask_type")             = 0,
          pybind11::arg("q_encoding_params")     = std::vector<at::Tensor>{},
          pybind11::arg("q_encoding_buckets")    = std::vector<at::Tensor>{},
          pybind11::arg("attn_mask_records")     = pybind11::none(),
          pybind11::arg("attn_mask_seqstart")    = pybind11::none(),
          pybind11::arg("attn_mask_ktiles")      = 0,
          pybind11::arg("context_lens")          = pybind11::none(),
          pybind11::arg("context_len")           = -1,
          pybind11::arg("context_causal")        = false,
          pybind11::arg("target_self")           = false);
}
