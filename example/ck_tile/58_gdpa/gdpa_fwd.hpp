// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/fmha.hpp"

#include <cassert>
#include <string>
#include <utility>

// GDPA forward: O = act(scale_s * Q K^T) V per head, an activation in place of softmax and no
// row normalization. It runs FmhaFwdKernel's GDPA pipeline
// (BlockFmhaPipelineQRKSVSTdmGdpaQLoop): gfx1250, fp16/bf16, head dim 128, FAST_GELU, no mask.

struct GdpaFwdFp16
{
};

struct GdpaFwdBf16
{
};

template <typename DataType>
struct GdpaFwdTypeConfig;

template <>
struct GdpaFwdTypeConfig<GdpaFwdFp16>
{
    using QDataType             = ck_tile::half_t;
    using KDataType             = ck_tile::half_t;
    using VDataType             = ck_tile::half_t;
    using BiasDataType          = ck_tile::half_t;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float;
    using SaccDataType          = float;
    using SMPLComputeDataType   = float;
    using PDataType             = ck_tile::half_t;
    using OaccDataType          = float;
    using ODataType             = ck_tile::half_t;
};

template <>
struct GdpaFwdTypeConfig<GdpaFwdBf16>
{
    using QDataType             = ck_tile::bf16_t;
    using KDataType             = ck_tile::bf16_t;
    using VDataType             = ck_tile::bf16_t;
    using BiasDataType          = ck_tile::bf16_t;
    using RandValOutputDataType = uint8_t;
    using LSEDataType           = float;
    using SaccDataType          = float;
    using SMPLComputeDataType   = float;
    using PDataType             = ck_tile::bf16_t;
    using OaccDataType          = float;
    using ODataType             = ck_tile::bf16_t;
};

struct gdpa_fwd_traits
{
    int hdim_q;
    int hdim_v;
    std::string data_type; // "fp16" or "bf16"
    bool is_group_mode;
    ck_tile::BlockAttentionActivationEnum activation =
        ck_tile::BlockAttentionActivationEnum::FAST_GELU;
    // Fused norms: O = RMSNorm(GDPA(Q', K, V) [+ Q']) [+ residual], Q' = Q or LayerNorm(Q), each
    // norm over a query row's every head (nhead_q * hdim values), with gdpa_fwd_args' weights,
    // bias, eps and residual. The Q residual and the layer norm come with the RMS norm only.
    bool fused_rms_norm       = false;
    bool fused_q_residual_add = false;
    bool fused_layernorm      = false;
};

// Q [*, nhead_q, hdim_q], K [*, nhead_k, hdim_q], V [*, nhead_k, hdim_v], O [*, nhead_q, hdim_v],
// rows of a head stride_* elements apart, heads nhead_stride_* apart.
// - batch mode: every batch has seqlen_q queries and seqlen_k keys, batch_stride_* apart.
// - group mode: batch b's queries are rows [seqstart_q[b], seqstart_q[b + 1]) of a packed
//   tensor, its keys rows [seqstart_k[b], seqstart_k[b + 1]) (device arrays of batch + 1
//   int32), batch_stride_* unused; seqlen_q / seqlen_k are the packed totals.
// max_seqlen_q / max_seqlen_k bound the batches' lengths: the dispatcher sizes the grid by
// max_seqlen_q and takes the K/V-resident kernel only when max_seqlen_k is short.
struct gdpa_fwd_args
{
    const void* q_ptr;
    const void* k_ptr;
    const void* v_ptr;
    void* o_ptr;

    const void* seqstart_q_ptr = nullptr;
    const void* seqstart_k_ptr = nullptr;

    ck_tile::index_t seqlen_q;
    ck_tile::index_t seqlen_k;
    ck_tile::index_t batch;
    ck_tile::index_t max_seqlen_q;
    ck_tile::index_t max_seqlen_k;
    ck_tile::index_t hdim_q;
    ck_tile::index_t hdim_v;
    ck_tile::index_t nhead_q;
    ck_tile::index_t nhead_k;

    float scale_s;

    ck_tile::index_t stride_q;
    ck_tile::index_t stride_k;
    ck_tile::index_t stride_v;
    ck_tile::index_t stride_o;
    ck_tile::index_t nhead_stride_q;
    ck_tile::index_t nhead_stride_k;
    ck_tile::index_t nhead_stride_v;
    ck_tile::index_t nhead_stride_o;
    ck_tile::index_t batch_stride_q = 0;
    ck_tile::index_t batch_stride_k = 0;
    ck_tile::index_t batch_stride_v = 0;
    ck_tile::index_t batch_stride_o = 0;

    // The fused norms (gdpa_fwd_traits): weights and a bias of nhead_q * hdim values of the
    // tensors' type, a row's heads one after another (null: 1 and 0), and a residual of O's
    // type and layout (O's strides), added to the rounded RMS norm (null: none).
    const void* rms_norm_weight_ptr  = nullptr;
    const void* layernorm_weight_ptr = nullptr;
    const void* layernorm_bias_ptr   = nullptr;
    const void* norm_residual_ptr    = nullptr;
    float rms_norm_eps               = 1e-5f;
    float layernorm_eps              = 1e-5f;

    // set to the selected instance's name when not null
    std::string* selected_kernel_name = nullptr;
};

template <typename Kernel>
auto gdpa_fwd_create_kargs_and_grids(gdpa_fwd_args args)
{
    assert(args.nhead_k > 0 && args.nhead_q % args.nhead_k == 0);
    const auto no_drop_seed_offset = std::make_pair(uint64_t{0}, uint64_t{0});
    auto kargs                     = [&] {
        if constexpr(Kernel::kIsGroupMode)
        {
            return Kernel::MakeKargsImpl(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         nullptr, // bias
                                         nullptr, // q/k/v descale
                                         nullptr,
                                         nullptr,
                                         nullptr, // rand_val
                                         nullptr, // lse
                                         args.o_ptr,
                                         args.seqstart_q_ptr,
                                         args.seqstart_k_ptr,
                                         nullptr, // seqlen_q_ptr
                                         nullptr, // seqlen_k_ptr
                                         nullptr, // block scale seqstarts
                                         nullptr,
                                         nullptr,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         0.f, // logits_soft_cap
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         0, // stride_bias
                                         0, // stride_randval
                                         args.stride_o,
                                         0, // stride q/k/v descale
                                         0,
                                         0,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         0, // nhead_stride_bias
                                         0, // nhead_stride_randval
                                         0, // nhead_stride_lse
                                         args.nhead_stride_o,
                                         0, // nhead_stride q/k/v descale
                                         0,
                                         0,
                                         0, // batch_stride q/k/v descale
                                         0,
                                         0,
                                         -1, // window_size_left
                                         -1, // window_size_right
                                         0,  // sink_size
                                         0,  // mask_type: no mask
                                         0,  // min_seqlen_q
                                         0.f,
                                         false,
                                         no_drop_seed_offset,
                                         0, // block_scale_size_q
                                         0  // block_scale_size_kv
            );
        }
        else
        {
            return Kernel::MakeKargsImpl(args.q_ptr,
                                         args.k_ptr,
                                         args.v_ptr,
                                         nullptr, // bias
                                         nullptr, // q/k/v descale
                                         nullptr,
                                         nullptr,
                                         nullptr, // rand_val
                                         nullptr, // lse
                                         args.o_ptr,
                                         args.seqlen_q,
                                         args.seqlen_k,
                                         args.hdim_q,
                                         args.hdim_v,
                                         args.nhead_q,
                                         args.nhead_q / args.nhead_k,
                                         args.scale_s,
                                         0.f, // logits_soft_cap
                                         args.stride_q,
                                         args.stride_k,
                                         args.stride_v,
                                         0, // stride_bias
                                         0, // stride_randval
                                         args.stride_o,
                                         0, // stride q/k/v descale
                                         0,
                                         0,
                                         args.nhead_stride_q,
                                         args.nhead_stride_k,
                                         args.nhead_stride_v,
                                         0, // nhead_stride_bias
                                         0, // nhead_stride_randval
                                         0, // nhead_stride_lse
                                         args.nhead_stride_o,
                                         0, // nhead_stride q/k/v descale
                                         0,
                                         0,
                                         args.batch_stride_q,
                                         args.batch_stride_k,
                                         args.batch_stride_v,
                                         0, // batch_stride_bias
                                         0, // batch_stride_randval
                                         0, // batch_stride_lse
                                         args.batch_stride_o,
                                         0, // batch_stride q/k/v descale
                                         0,
                                         0,
                                         -1, // window_size_left
                                         -1, // window_size_right
                                         0,  // sink_size
                                         0,  // mask_type: no mask
                                         0.f,
                                         false,
                                         no_drop_seed_offset,
                                         0, // block_scale_size_q
                                         0  // block_scale_size_kv
            );
        }
    }();

    if constexpr(Kernel::kHasRowNormKargs)
    {
        kargs.rms_norm_weight_ptr  = args.rms_norm_weight_ptr;
        kargs.layernorm_weight_ptr = args.layernorm_weight_ptr;
        kargs.layernorm_bias_ptr   = args.layernorm_bias_ptr;
        kargs.norm_residual_ptr    = args.norm_residual_ptr;
        kargs.rms_norm_eps         = args.rms_norm_eps;
        kargs.layernorm_eps        = args.layernorm_eps;
    }

    // (the q-loop orders its tiles itself: no uniform_seqlens hint, no padded-seqlen_k grid)
    const dim3 grids = Kernel::GridSize(args.batch, args.nhead_q, args.max_seqlen_q, args.hdim_v);
    return ck_tile::make_tuple(kargs, grids);
}

// one instance's static description; the generated dispatcher picks an instance by it
template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
          ck_tile::index_t kBlockPerCu_, // 1: K and V resident, -1: the q-loop
          bool kPadS_,
          bool kPadSK_,
          ck_tile::BlockAttentionActivationEnum Activation_,
          bool kRmsNorm_   = false, // the mega kernel, with ...
          bool kQResidual_ = false, // ... the Q residual
          bool kLayerNorm_ = false, // ... the layer norm of Q
          bool kAffine_    = false, // ... the norms' weights and bias
          bool kStreamKV_  = false, // ... the keys streaming through LDS
          bool kQKept_     = false>     // ... the residual past the RMS norm Q itself
struct gdpa_fwd_traits_
{
    static constexpr ck_tile::index_t HDim        = HDim_;
    using DataType                                = ck_tile::remove_cvref_t<DataType_>;
    static constexpr bool kIsGroupMode            = kIsGroupMode_;
    static constexpr ck_tile::index_t kBlockPerCu = kBlockPerCu_;
    static constexpr bool kPadS                   = kPadS_;
    static constexpr bool kPadSK                  = kPadSK_;
    static constexpr auto Activation              = Activation_;
    static constexpr bool kRmsNorm                = kRmsNorm_;
    static constexpr bool kQResidual              = kQResidual_;
    static constexpr bool kLayerNorm              = kLayerNorm_;
    static constexpr bool kAffine                 = kAffine_;
    static constexpr bool kStreamKV               = kStreamKV_;
    static constexpr bool kQKept                  = kQKept_;
};

template <typename Traits_, typename Arch = void>
float gdpa_fwd_(const ck_tile::stream_config&, gdpa_fwd_args);

// Runs the GDPA instance the arguments select; -1 when none supports them (other data types,
// head dims or activations, a bad O layout, nhead_q not a positive multiple of a positive
// nhead_k, negative lengths, norm arguments without their norm). With no batches or no queries it
// launches nothing and returns 0.
float gdpa_fwd(gdpa_fwd_traits, gdpa_fwd_args, const ck_tile::stream_config&);
