// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/fmha.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// GDPA forward: O = act(scale_s * Q K^T) V per head, an activation in place of softmax and no
// row normalization. It runs FmhaFwdKernel's GDPA pipeline
// (BlockFmhaPipelineQRKSVSTdmGdpa): gfx1250, fp16/bf16, head dim 128; the activation, the
// masks, the Q encodings and the fused norms are gdpa_fwd_args'.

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
    // The pre-norm block, fused: O = RMSNorm(GDPA(Q', K, V) + Q') [+ residual],
    // Q' = LayerNorm(Q), each norm over a query row's every head (nhead_q * hdim values), with
    // gdpa_fwd_args' weights, bias, eps and residual.
    bool fused_prenorm = false;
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

    // The pre-norm block (gdpa_fwd_traits::fused_prenorm): weights and a bias of nhead_q * hdim
    // values of the tensors' type, a row's heads one after another (null: 1 and 0).
    // prenorm_residual: O = Q + RMSNorm(...), the block's residual, Q itself (added to the RMS
    // norm in fp32); the kernel keeps Q in LDS for it, so Q and O have one layout (stride_q ==
    // stride_o, nhead_stride_q == nhead_stride_o, and in batch mode batch_stride_q ==
    // batch_stride_o).
    const void* rms_norm_weight_ptr  = nullptr;
    const void* layernorm_weight_ptr = nullptr;
    const void* layernorm_bias_ptr   = nullptr;
    bool prenorm_residual            = false;
    float rms_norm_eps               = 1e-5f;
    float layernorm_eps              = 1e-5f;
    // The activation, a ck_tile::AttentionActivationId (3: fast_gelu), or one a query head (a
    // device array of nhead_q int32), which takes its place.
    int32_t activation_id              = 3;
    const int32_t* head_activation_ptr = nullptr;
    // P = act(scale_s * S) * out_scale: a scale past the activation
    float out_scale = 1.f;
    // A mask, as fmha_fwd_args has it: with mask_type 1 (top-left) or 2 (bottom-right; mask_enum,
    // ck_tile::GenericAttentionMaskEnum), query i of a batch takes its keys j with
    //   i + shift - window_size_left <= j <= i + shift + window_size_right,
    // a bound below 0 (or of gdpa_fwd_window_none or more) being none; shift 0 from the
    // top-left, the batch's seqlen_k - seqlen_q from the bottom-right (the windows aligned at
    // the batch's last query and key, the queries max_seqlen_q leaves out counted).
    // Causal attention is window_size_right 0 with no left bound. mask_type 0: every key.
    ck_tile::index_t mask_type         = 0;
    ck_tile::index_t window_size_left  = -1;
    ck_tile::index_t window_size_right = -1;
    // ... and, among the keys the windows keep, the keys a bit mask of (query, key) pairs keeps
    // (null: all; device memory): a pair the mask leaves out contributes nothing, as a key out of
    // the window. It is a record a query tile -- gdpa_fwd_attn_mask_tile_rows (128) queries of a
    // batch, counted from the batch's first -- the batch's tiles one after another, each of
    // gdpa_fwd_attn_mask_record_words(attn_mask_ktiles) 32-bit words, laid out as
    // ck_tile::QrTdmGdpaPairMask::records says (word 0: the key tiles of 32 keys the tile keeps
    // a key of; then a bit a pair).
    // Bits of queries and keys past the batch's are ignored. attn_mask_ktiles is the key tiles
    // a record has room for, the longest batch's at least (below 32768). Batch b's first
    // record is record attn_mask_seqstart_ptr[b] (a device array of batch int32; batches may
    // share records), or in batch mode, without it, b * ceil(seqlen_q / 128). The query
    // tiles are the batch's before max_seqlen_q cuts it; with broadcast_q every batch still
    // has its own records. gdpa_fwd_attn_mask_pack() builds the records on the host.
    const uint32_t* attn_mask_ptr         = nullptr;
    const int32_t* attn_mask_seqstart_ptr = nullptr;
    ck_tile::index_t attn_mask_ktiles     = 0;
    // A context / target mask, on top of the masks above: the first context_len_ptr[b]
    // positions of batch b (a device array of batch int32; null: context_len of every batch,
    // below 0 none) are its context, queries and keys alike, the positions past it its
    // targets. A query of the context keeps the context's keys -- with context_causal the keys
    // up to its own position --, a target keeps the context's keys and, with target_self, the
    // key at its own position. A context no shorter than the keys leaves every key in it
    // (cross attention); a query tile takes only the key tiles it keeps a key of.
    const int32_t* context_len_ptr = nullptr;
    int32_t context_len            = -1;
    bool context_causal            = false;
    bool target_self               = false;

    // Group mode, which rows a batch's queries, keys and output are (device arrays of int32):
    // - seqstart_pairs: seqstart_q_ptr / seqstart_k_ptr hold a (start, end) pair a batch
    //   (2 * batch values) instead of batch + 1 starts: the batches' rows may overlap;
    // - kv_batch_ptr [batch]: batch b's keys are key batch kv_batch_ptr[b]'s, so several
    //   batches share one set of keys (seqstart_k_ptr then has the key batches);
    // - broadcast_q: every batch's queries are batch 0's (seqstart_q_ptr has that one batch);
    // - seqstart_o_ptr [batch]: batch b's first row of O (null: its queries' first row; needed
    //   with broadcast_q on more than one batch). With seqstart_pairs it is laid out as the
    //   pairs are: batch b's first row is seqstart_o_ptr[2 b].
    // A batch's queries past max_seqlen_q are left out: the rows of O of such queries are not
    // written. Batch mode has none of these (gdpa_fwd() takes no such call).
    const int32_t* kv_batch_ptr = nullptr;
    // (the key batches kv_batch_ptr points into, if known: fewer than the batches, a
    // workgroup takes the batches in a row on the same keys at once; 0: not known)
    ck_tile::index_t key_batches  = 0;
    const int32_t* seqstart_o_ptr = nullptr;
    bool seqstart_pairs           = false;
    bool broadcast_q              = false;

    // Q encoding tables: query row i takes
    //   Q[i] + sum over the tables t of q_encoding_ptr[t][q_encoding_bucket_ptr[t][i]],
    // added in fp32 and rounded to Q's type once (with fused_prenorm that is the block's x: its
    // layer norm and prenorm_residual take the encoded Q). Table t (null: none; device memory, of
    // Q's type) has a row of hdim_q values a bucket and head: a bucket's rows q_encoding_stride[t]
    // elements after the last one's, a head's q_encoding_nhead_stride[t] after the last head's
    // (0: one row for every head). q_encoding_bucket_ptr[t] (a device array of int32) has the
    // bucket of each query row, as Q's rows are counted: the packed rows in group mode (a
    // batch's first row at its seqstart_q), seqlen_q a batch in batch mode.
    static constexpr int kQEncodings                      = 5;
    const void* q_encoding_ptr[kQEncodings]               = {};
    const int32_t* q_encoding_bucket_ptr[kQEncodings]     = {};
    ck_tile::index_t q_encoding_stride[kQEncodings]       = {};
    ck_tile::index_t q_encoding_nhead_stride[kQEncodings] = {};

    // The fused norms on more than three query heads: scratch memory of
    // gdpa_fwd_norm_scratch_floats() floats, whatever its contents (the workgroups of a row's
    // heads exchange the row sums through it).
    void* norm_scratch_ptr = nullptr;

    // set to the selected instance's name when not null
    std::string* selected_kernel_name = nullptr;
};

// A window size from which gdpa_fwd_args::window_size_left / window_size_right are no bound
// (a batch has fewer rows).
inline constexpr ck_tile::index_t gdpa_fwd_window_none = 0x40000000;

// gdpa_fwd_args::attn_mask_ptr's records: the queries a record covers, the keys of a key
// tile, and the words of a record with room for ktiles key tiles.
inline constexpr ck_tile::index_t gdpa_fwd_attn_mask_tile_rows = 128;
inline constexpr ck_tile::index_t gdpa_fwd_attn_mask_tile_keys = 32;
inline constexpr std::size_t gdpa_fwd_attn_mask_record_words(ck_tile::index_t ktiles)
{
    return 1 + static_cast<std::size_t>(gdpa_fwd_attn_mask_tile_rows) * ktiles;
}

// The records of gdpa_fwd_args::attn_mask_ptr for batches of seqlens_q[b] queries and
// seqlens_k[b] keys, built on the host: kept(b, i, j) says whether batch b's query i keeps its
// key j. words: the records; seqstart: each batch's first record (attn_mask_seqstart_ptr);
// ktiles: the key tiles a record holds (attn_mask_ktiles). With tight false the records'
// first words name every key tile and no tile as wholly kept (the kernels then test every
// pair: the same result).
struct gdpa_fwd_attn_mask
{
    std::vector<uint32_t> words;
    std::vector<int32_t> seqstart;
    ck_tile::index_t ktiles = 0;
};
template <typename Kept>
gdpa_fwd_attn_mask gdpa_fwd_attn_mask_pack(const std::vector<int>& seqlens_q,
                                           const std::vector<int>& seqlens_k,
                                           Kept&& kept,
                                           bool tight = true)
{
    std::vector<int32_t> seqstart;
    constexpr int kRows = gdpa_fwd_attn_mask_tile_rows;
    constexpr int kKeys = gdpa_fwd_attn_mask_tile_keys;
    int max_k           = 1;
    for(int sk : seqlens_k)
        max_k = std::max(max_k, sk);
    const ck_tile::index_t ktiles = (max_k + kKeys - 1) / kKeys;
    const std::size_t record      = gdpa_fwd_attn_mask_record_words(ktiles);
    int32_t tiles                 = 0;
    for(int sq : seqlens_q)
    {
        seqstart.push_back(tiles);
        tiles += (sq + kRows - 1) / kRows;
    }
    std::vector<uint32_t> words(std::max<std::size_t>(tiles, 1) * record, 0u);
    // one batch at a time on each thread (kept is called from several)
    const auto pack_batch = [&](std::size_t b) {
        const int sq = seqlens_q[b], sk = seqlens_k[b];
        const int nk = (sk + kKeys - 1) / kKeys;
        std::vector<int> kept_of(std::max(nk, 1));
        for(int tile = 0; tile * kRows < sq; ++tile)
        {
            uint32_t* const rec = words.data() + (seqstart[b] + tile) * record;
            const int rows      = std::min(sq, (tile + 1) * kRows) - tile * kRows;
            std::fill(kept_of.begin(), kept_of.end(), 0);
            for(int r = 0; r < rows; ++r)
                for(int j = 0; j < sk; ++j)
                {
                    if(!kept(static_cast<int>(b), tile * kRows + r, j))
                        continue;
                    const int key = j % kKeys;
                    rec[1 + ((r / 16) * ktiles + j / kKeys) * 16 + 8 * (key / 16) + key % 8] |=
                        1u << (r % 16 + 16 * ((key % 16) / 8));
                    ++kept_of[j / kKeys];
                }
            // the key tiles with a pair kept, and whether every pair of these key tiles is
            int lo = nk, hi = 0;
            for(int t = 0; t < nk; ++t)
                if(kept_of[t] > 0)
                {
                    lo = std::min(lo, t);
                    hi = t + 1;
                }
            if(hi <= lo)
                lo = hi = 0;
            bool all = hi > lo;
            for(int t = lo; t < hi; ++t)
                all = all && kept_of[t] == rows * (std::min(sk, (t + 1) * kKeys) - t * kKeys);
            rec[0] = tight ? static_cast<uint32_t>(lo) | static_cast<uint32_t>(hi) << 15 |
                                 (all ? 1u << 30 : 0u)
                           : static_cast<uint32_t>(nk) << 15;
        }
    };
    const std::size_t batches     = seqlens_q.size();
    const std::size_t num_threads = std::max<std::size_t>(
        1, std::min<std::size_t>(std::thread::hardware_concurrency(), batches));
    std::vector<std::thread> threads;
    for(std::size_t t = 0; t < num_threads; ++t)
        threads.emplace_back([&, t] {
            for(std::size_t b = t; b < batches; b += num_threads)
                pack_batch(b);
        });
    for(auto& t : threads)
        t.join();
    return {std::move(words), std::move(seqstart), ktiles};
}

// The floats gdpa_fwd_args::norm_scratch_ptr holds for the fused norms on nhead_q query heads
// of query_rows rows (group mode: the packed total; batch mode: batch * seqlen_q). 0: none
// needed.
// (the heads a workgroup takes and the floats it has in the scratch: the pre-norm kernels'
// kTeams and kHeadClusterFloats, checked where the kernel is known)
inline constexpr ck_tile::index_t gdpa_fwd_norm_group_heads  = 3;
inline constexpr ck_tile::index_t gdpa_fwd_norm_group_floats = 3;
inline std::size_t gdpa_fwd_norm_scratch_floats(ck_tile::index_t nhead_q, std::size_t query_rows)
{
    if(nhead_q <= gdpa_fwd_norm_group_heads)
        return 0;
    return query_rows * ((nhead_q + gdpa_fwd_norm_group_heads - 1) / gdpa_fwd_norm_group_heads) *
           gdpa_fwd_norm_group_floats;
}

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

    if constexpr(Kernel::kHasGdpaKargs)
    {
        kargs.activation          = args.activation_id;
        kargs.head_activation_ptr = args.head_activation_ptr;
        kargs.out_scale           = args.out_scale;
        kargs.mask_type           = args.mask_type;
        // (a bound of gdpa_fwd_window_none or more is past any batch: none, as the kernels'
        // own; the kernels' row arithmetic stays within 32 bits)
        const auto window = [&](ck_tile::index_t size) -> int32_t {
            return args.mask_type != 0 && size < gdpa_fwd_window_none ? size : -1;
        };
        kargs.window_size_left       = window(args.window_size_left);
        kargs.window_size_right      = window(args.window_size_right);
        kargs.attn_mask_ptr          = args.attn_mask_ptr;
        kargs.attn_mask_seqstart_ptr = args.attn_mask_seqstart_ptr;
        kargs.attn_mask_ktiles       = args.attn_mask_ktiles;
        kargs.context_len_ptr        = args.context_len_ptr;
        kargs.context_len            = args.context_len;
        kargs.context_causal         = args.context_causal;
        kargs.target_self            = args.target_self;
        if constexpr(Kernel::kIsGroupMode)
        {
            kargs.kv_batch_ptr   = args.kv_batch_ptr;
            kargs.seqstart_o_ptr = args.seqstart_o_ptr;
            kargs.seqstart_pairs = args.seqstart_pairs;
            kargs.broadcast_q    = args.broadcast_q;
            kargs.max_seqlen_q   = args.max_seqlen_q;
        }
    }
    if constexpr(Kernel::kHasGdpaQEncodingKargs)
    {
        static_assert(gdpa_fwd_args::kQEncodings == Kernel::kGdpaQEncodings);
        // (the kernel takes the tables given one after another, from the first)
        int given = 0;
        for(int t = 0; t < gdpa_fwd_args::kQEncodings; ++t)
        {
            if(args.q_encoding_ptr[t] == nullptr)
                continue;
            kargs.q_encoding_ptr[given]          = args.q_encoding_ptr[t];
            kargs.q_encoding_bucket_ptr[given]   = args.q_encoding_bucket_ptr[t];
            kargs.q_encoding_stride[given]       = args.q_encoding_stride[t];
            kargs.q_encoding_nhead_stride[given] = args.q_encoding_nhead_stride[t];
            ++given;
        }
    }
    if constexpr(Kernel::kHasGdpaNormKargs)
    {
        static_assert(Kernel::HeadClusterSize(gdpa_fwd_norm_group_heads + 1) == 2 &&
                      Kernel::HeadClusterSize(gdpa_fwd_norm_group_heads) == 1 &&
                      Kernel::kHeadClusterFloats == gdpa_fwd_norm_group_floats);
        kargs.rms_norm_weight_ptr  = args.rms_norm_weight_ptr;
        kargs.layernorm_weight_ptr = args.layernorm_weight_ptr;
        kargs.layernorm_bias_ptr   = args.layernorm_bias_ptr;
        kargs.prenorm_residual     = args.prenorm_residual;
        kargs.norm_scratch_ptr     = args.norm_scratch_ptr;
        kargs.rms_norm_eps         = args.rms_norm_eps;
        kargs.layernorm_eps        = args.layernorm_eps;
    }

    // (the rotating kernel orders its tiles itself: no uniform_seqlens hint, no padded-seqlen_k
    // grid) Several batches on one set of keys (kv_batch_ptr), K and V resident: a workgroup takes
    // a run of consecutive batches, the batches in a row on the same keys at once, the keys staged
    // once (FmhaFwdBatchRunKernel). The run is a few times the batches a key batch has on
    // average (key_batches: without it, or with a key batch each, a workgroup a batch as ever),
    // and leaves the grid its workgroups (the dispatch's two a CU).
    ck_tile::index_t grid_batches = args.batch;
    if constexpr(Kernel::kBatchRuns)
    {
        // (not with a mask of pairs or a context: such calls keep a workgroup a batch, on
        // the run-time copy)
        if(args.kv_batch_ptr != nullptr && args.key_batches > 0 && args.key_batches < args.batch &&
           args.attn_mask_ptr == nullptr && args.context_len_ptr == nullptr && args.context_len < 0)
        {
            const ck_tile::long_index_t workgroups =
                static_cast<ck_tile::long_index_t>(args.batch) * args.nhead_q *
                ck_tile::integer_divide_ceil(ck_tile::max(args.max_seqlen_q, 1), Kernel::kGridM0);
            const ck_tile::index_t shared =
                ck_tile::integer_divide_ceil(args.batch, args.key_batches);
            ck_tile::index_t run = 2;
            while(run < 2 * shared && run < Kernel::kBatchRunMax)
                run *= 2;
            while(run > 1 && workgroups / run < 2 * Kernel::NumCus())
                run /= 2;
            if(run > 1)
            {
                kargs.batch_run = static_cast<int16_t>(run);
                kargs.batches   = args.batch;
                grid_batches    = ck_tile::integer_divide_ceil(args.batch, run);
            }
        }
    }
    const dim3 grids = Kernel::GridSize(grid_batches, args.nhead_q, args.max_seqlen_q, args.hdim_v);
    return ck_tile::make_tuple(kargs, grids);
}

// one instance's static description; the generated dispatcher picks an instance by it
template <ck_tile::index_t HDim_,
          typename DataType_,
          bool kIsGroupMode_,
          ck_tile::index_t kBlockPerCu_, // 1: K and V resident, -1: the rotating kernel
          bool kPadS_,
          bool kPadSK_,
          ck_tile::BlockAttentionActivationEnum Activation_,
          bool kPreNorm_ = false, // the pre-norm block's kernel ...
          bool kQKept_   = false>   // ... that keeps a tile's Q in LDS
struct gdpa_fwd_traits_
{
    static constexpr ck_tile::index_t HDim        = HDim_;
    using DataType                                = ck_tile::remove_cvref_t<DataType_>;
    static constexpr bool kIsGroupMode            = kIsGroupMode_;
    static constexpr ck_tile::index_t kBlockPerCu = kBlockPerCu_;
    static constexpr bool kPadS                   = kPadS_;
    static constexpr bool kPadSK                  = kPadSK_;
    static constexpr auto Activation              = Activation_;
    static constexpr bool kPreNorm                = kPreNorm_;
    static constexpr bool kQKept                  = kQKept_;
};

template <typename Traits_, typename Arch = void>
float gdpa_fwd_(const ck_tile::stream_config&, gdpa_fwd_args);

// Runs the GDPA instance the arguments select; -1 when none supports the arguments (other data
// types, head dims or activations, a bad O layout, nhead_q not a positive multiple of a positive
// nhead_k, negative lengths, norm arguments without the norm, Q encoding tables without
// buckets). With no batches or no queries it
// launches nothing and returns 0.
float gdpa_fwd(gdpa_fwd_traits, gdpa_fwd_args, const ck_tile::stream_config&);
