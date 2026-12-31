// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_pingpong.hpp"
#include "ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_tdm_pingpong_policy.hpp"

namespace ck_tile {

namespace detail {

// qr_tdm_pingpong's arena (K0, K1, S, V0, V1) with Q in a region of its own, so the next Q
// tile's transfer runs under the current tile's gemms, O staged in Q's region, a third and a
// fourth K buffer and a third V buffer.
template <typename Problem, typename QPadding, typename KPadding, typename VPadding>
struct QrTdmGdpaRotatingLdsArenaLayout
{
    using PingPong = QrTdmPingPongLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;
    using Shape    = typename Problem::BlockFmhaShape;

    static constexpr index_t kRegionAlignment = PingPong::kRegionAlignment;
    static constexpr index_t kQBytes          = PingPong::kQBytes;
    static constexpr index_t kKBytes          = PingPong::kKBytes;
    static constexpr index_t kVBytes          = PingPong::kVBytes;
    static constexpr index_t kK0Offset        = PingPong::kK0Offset;
    static constexpr index_t kK1Offset        = PingPong::kK1Offset;
    static constexpr index_t kSOffset         = PingPong::kSOffset;
    static constexpr index_t kV0Offset        = PingPong::kV0Offset;
    static constexpr index_t kV1Offset        = PingPong::kV1Offset;
    static constexpr bool kDoubleV            = PingPong::kDoubleV;
    static constexpr bool kSingleK            = PingPong::kSingleK;
    static constexpr index_t kArenaBudget     = PingPong::kArenaBudget;
    static constexpr bool kQOnBothV           = false;
    static constexpr index_t kQOffset =
        integer_least_multiple(kV1Offset + kVBytes, kRegionAlignment);
    // O staged for the async store (StoreOTile): kM0 rows of kN1 values, a row's bytes padded
    // to 32 past a multiple of 128 (the O tile's 16-byte LDS writes then spread over the
    // banks), in Q's region. A query tile's O is stored after the next Q is read into
    // registers, and the region takes the Q after it once the store is done.
    static constexpr index_t kOVec = 16 / static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kORowBytes =
        Shape::kN1 * static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kORowStride =
        (kORowBytes + ((32 - kORowBytes) % 128 + 128) % 128) /
        static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kOBytes =
        Shape::kM0 * kORowStride * static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kOOffset = kQOffset;
    // K is issued three trips ahead and V two: two more K buffers and a third V buffer after
    // the Q / O region
    static constexpr index_t kK2Offset =
        integer_least_multiple(kQOffset + max(kQBytes, kOBytes), PingPong::kKAlignment);
    static constexpr index_t kK3Offset =
        integer_least_multiple(kK2Offset + kKBytes, PingPong::kKAlignment);
    static constexpr index_t kV2Offset =
        integer_least_multiple(kK3Offset + kKBytes, kRegionAlignment);
    // ... and the kernel's run-time arguments, read where a trip needs the arguments (kParkBytes a
    // team: ParkNormArgs)
    static constexpr index_t kParkBytes  = 160;
    static constexpr index_t kParkOffset = integer_least_multiple(kV2Offset + kVBytes, 64);
    static constexpr index_t kArenaBytes = integer_least_multiple(kParkOffset + kParkBytes, 1024);
    // three workgroups on a WGP (the pipeline's kBlockPerCu): a third of its LDS each, which
    // the pipeline checks (QrTdmGdpaResidentLdsArenaLayout derives from this one)
    static constexpr index_t kRotatingArenaBudget = 320 * 1024 / 3;
};

// The resident-K/V arena: one workgroup of kTeams teams (4 waves each) takes a WGP's whole LDS.
// Every key tile of a batch of up to kKSlots * kN0 keys is staged once ([K tiles][V tiles]) and
// read by every team; behind the key tiles each team has a Q / O region.
//
// kHeadTeams (the pre-norm kernel): a team takes a head of its own, every team the same query
// tiles, so each team stages its head's key tiles ([K tiles][V tiles], kHeadStride apart, up to
// kKSlots * kN0 keys at a time), and behind the Q / O regions the teams exchange the heads'
// row sums (two buffers of kNormSums sums of kM0 rows a team, taken in turn).
template <typename Problem,
          typename QPadding,
          typename KPadding,
          typename VPadding,
          bool kHeadTeams_ = false>
struct QrTdmGdpaResidentLdsArenaLayout
    : QrTdmGdpaRotatingLdsArenaLayout<Problem, QPadding, KPadding, VPadding>
{
    using Rotating = QrTdmGdpaRotatingLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;
    using PingPong = typename Rotating::PingPong;
    using Shape    = typename Rotating::Shape;

    static constexpr index_t kTeams  = 3; // BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy's
    static constexpr bool kHeadTeams = kHeadTeams_;
    // key tiles staged at once: a batch's 384 keys (codegen's GFX125_GDPA_RESIDENT_MAX_KEYS);
    // a team's 128 with a head a team
    static constexpr index_t kKSlots = (kHeadTeams ? 128 : 384) / Shape::kN0;
    static constexpr index_t kKStride =
        integer_least_multiple(Rotating::kKBytes, PingPong::kKAlignment);
    static constexpr index_t kVStride =
        integer_least_multiple(Rotating::kVBytes, Rotating::kRegionAlignment);
    static constexpr index_t kKResOffset = 0;
    static constexpr index_t kVResOffset =
        integer_least_multiple(kKSlots * kKStride, Rotating::kRegionAlignment);
    // O staged at Q's row stride (Q's rows with QPadding's pad): a wave stages its O rows over
    // the Q rows it read (the QK and the PV gemm give a wave the same rows), so no wave writes
    // a row another has yet to read and a team needs no barrier
    static constexpr index_t kORowStride =
        (Rotating::kORowBytes + (QPadding::kEnabled ? QPadding::kPadBytes : 0)) /
        static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kOBytes =
        Shape::kM0 * kORowStride * static_cast<index_t>(sizeof(typename Problem::ODataType));
    // (Q's LDS rows: kM0 - 1 strides and a row)
    static_assert(Rotating::kQBytes ==
                      ((Shape::kM0 - 1) * kORowStride + Shape::kN1) *
                          static_cast<index_t>(sizeof(typename Problem::ODataType)),
                  "O is staged over Q's rows");
    // a head's key tiles (kHeadTeams: one block a team)
    static constexpr index_t kHeadStride =
        integer_least_multiple(kVResOffset + kKSlots * kVStride, Rotating::kRegionAlignment);
    // Q kept (BlockFmhaPipelineQRKSVSTdmGdpaPreNormPolicy::kQKept): a team's second Q region, its
    // last two K slots and first two V slots; K rotates through its first two slots, V through
    // its last two
    static constexpr index_t kKeptKSlots  = 2;
    static constexpr index_t kKeptVSlot0  = 2;
    static constexpr index_t kKeptQOffset = kKResOffset + kKeptKSlots * kKStride;
    static constexpr index_t kKeptQBytes  = kVResOffset + kKeptVSlot0 * kVStride - kKeptQOffset;
    static constexpr index_t kTeamOffset  = (kHeadTeams ? kTeams : 1) * kHeadStride;
    static constexpr index_t kTeamBytes =
        integer_least_multiple(max(Rotating::kQBytes, kOBytes), Rotating::kRegionAlignment);
    // the teams' row sums (kHeadTeams): the layer norm's buffer (a sum and a sum of squares),
    // then the RMS norm's (a sum of squares)
    static constexpr index_t kNormSums   = 2;
    static constexpr index_t kNormOffset = kTeamOffset + kTeams * kTeamBytes;
    static constexpr index_t kNormBufSize =
        kNormSums * kTeams * Shape::kM0 * static_cast<index_t>(sizeof(float));
    static constexpr index_t kNormBytes = kNormBufSize + kNormBufSize / kNormSums;
    static constexpr index_t kArenaBudget =
        320 * 1024; // a WGP's LDS
                    // ... and each team keeps its norm arguments here between the tiles (kParkBytes
                    // a team)
    static constexpr index_t kParkOffset = kNormOffset + (kHeadTeams ? kNormBytes : 0);
    static constexpr index_t kParkBytes  = kHeadTeams ? 128 : 160;
    // ... and its head's norm columns (a value a column of O each): the RMS norm's weights, the
    // layer norm's weights and its bias
    static constexpr index_t kWeightOffset = kParkOffset + kTeams * kParkBytes;
    static constexpr index_t kWeightBytes =
        Shape::kN1 * static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kWeightSets = 3;
    // ... and its head's Q encodings (QrTdmGdpaQEncodings; the kernels without a head a team
    // keep the encodings in the park region)
    static constexpr index_t kEncodingOffset =
        kWeightOffset + (kHeadTeams ? kTeams * kWeightSets * kWeightBytes : 0);
    static constexpr index_t kEncodingBytes = 128;
    static constexpr index_t kArenaBytes =
        integer_least_multiple(kEncodingOffset + (kHeadTeams ? kTeams * kEncodingBytes : 0), 1024);
    static_assert(kArenaBytes <= kArenaBudget);
};

} // namespace detail

struct BlockFmhaPipelineQRKSVSTdmGdpaRotatingPolicy : BlockFmhaPipelineQRKSVSTdmPingPongPolicy
{
    // teams of a workgroup (see BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy)
    static constexpr index_t kTeams = 1;

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout =
        detail::QrTdmGdpaRotatingLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;
};

// BlockFmhaPipelineQRKSVSTdmGdpa with K and V resident (batches of up to
// LdsArenaLayout::kKSlots key tiles): a workgroup is kTeams teams of the tile's 4 waves, the
// kernel's translation unit defines CK_TILE_WARP_TEAM_SIZE (get_warp_id is then the wave's index
// in its team).
struct BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy : BlockFmhaPipelineQRKSVSTdmPingPongPolicy
{
    static constexpr index_t kTeams = 3;

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout =
        detail::QrTdmGdpaResidentLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;
};

// The pre-norm kernel: BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy's workgroup with a head a team
// (kHeadTeams: nhead_q == kTeams), every team on the same query tiles, so the workgroup holds a
// query row's every head and normalizes it:
//   O = RMSNorm(GDPA(Q', K, V) + Q') [+ Q], Q' = LayerNorm(Q),
// both norms over a row's kTeams * kN1 values (QrTdmGdpaRunArgs: weights, bias, eps).
// kQKept: the [+ Q] residual. A team keeps a tile's Q in LDS, in a second Q region made of four
// key slots, and the keys rotate through the two K and two V buffers left.
template <bool kQKept_ = false>
struct BlockFmhaPipelineQRKSVSTdmGdpaPreNormPolicy : BlockFmhaPipelineQRKSVSTdmPingPongPolicy
{
    static constexpr index_t kTeams  = 3;
    static constexpr bool kHeadTeams = true;
    static constexpr bool kQKept     = kQKept_;

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout =
        detail::QrTdmGdpaResidentLdsArenaLayout<Problem, QPadding, KPadding, VPadding, true>;
};

// The pre-norm kernel's norms: a weight (and bias) a column of this wave's head, kN1 values of the
// tensors' type each, or null (1 and 0).
struct QrTdmGdpaRunArgs
{
    const void* rms_norm_weight  = nullptr;
    const void* layernorm_weight = nullptr;
    const void* layernorm_bias   = nullptr;
    // Q is added past the RMS norm (kQKept: the block's residual)
    bool residual = false;
    // this (batch, head)'s rows from the workgroup's first on
    index_t rows        = 0;
    float rms_norm_eps  = 1e-5f;
    float layernorm_eps = 1e-5f;
    // The heads of this wave's workgroup may be fewer than its teams: 1 / the head count, and
    // whether this wave's team has a head (a team past the heads runs the workgroup's first
    // head once more and adds nothing to the rows' sums).
    float inv_heads  = 1.f / 3;
    bool head_counts = true;
    // More heads than a workgroup's teams: a cluster of `groups` workgroups takes a query
    // tile's heads, the teams' number each and the last one last_group_heads. The cluster's
    // workgroups exchange the rows' sums through memory, `exchange`: three floats a workgroup of
    // this workgroup's rows from its first on (in the order of rows), exchange_stride floats a row
    // and exchange_group_stride a workgroup apart, the first workgroup's first. group: this
    // workgroup; heads_share: its heads over the row's; inv_row_heads: 1 / the row's heads. this
    // wave's head's activation, an AttentionActivationId (3: fast_gelu)
    int32_t activation = 3;
    // P = act(scale_s S) * out_scale
    float out_scale = 1.f;
    // A mask: query i of a batch takes its keys j with
    //   i + window_shift - window_size_left <= j <= i + window_shift + window_size_right,
    // a bound below 0 being none (both: every key). window_shift 0 aligns the windows at the
    // batch's first query and key, seqlen_k - seqlen_q at its last (causal: right 0, no left).
    int32_t window_size_left      = -1;
    int32_t window_size_right     = -1;
    int32_t window_shift          = 0;
    bool clustered                = false;
    float* exchange               = nullptr;
    index_t exchange_stride       = 0;
    index_t exchange_group_stride = 0;
    index_t groups                = 1;
    index_t group                 = 0;
    float last_group_heads        = 3.f;
    float heads_share             = 1.f;
    float inv_row_heads           = 1.f / 3;
};

// A mask of (query, key) pairs (the kernels' run-time copy), on top of the windows of
// QrTdmGdpaRunArgs: a pair it leaves out has a score of 0, as a key out of a window.
struct QrTdmGdpaPairMask
{
    // A bit mask (null: none): a record a query tile of the batch, the workgroup's first query
    // tile's first, each 1 + kM0 * ktiles words of 32 bits:
    //   word 0: the key tiles [lo, hi) any of the tile's queries keeps a key of (lo: bits
    //           0..14, hi: bits 15..29); bit 30: every pair of the tile is kept;
    //   word 1 + (g * ktiles + t) * 16 + 8 * h + i, bit r + 16 * e (r < 16; h, e < 2; i < 8):
    //           the tile's query 16 * g + r keeps the batch's key 32 * t + 16 * h + 8 * e + i
    //           (a word has the lanes' bits of a score register).
    const uint32_t* records = nullptr;
    index_t ktiles          = 0;
    // A context of the batch's first c positions, queries and keys (kNoContext: none), c in
    // the low bits: a query of the context keeps the context's keys (kContextCausal: the keys
    // up to its own position), a query past it (a target) keeps the context's keys and,
    // with kTargetSelf, the key at its own position.
    static constexpr uint32_t kNoContext     = 0x3fffffffu;
    static constexpr uint32_t kContextCausal = 1u << 30;
    static constexpr uint32_t kTargetSelf    = 1u << 31;
    uint32_t context                         = kNoContext;
    // (A call with a mask of pairs is marked in the pipeline's window_size_right, this added
    // to the bound -- or to the largest one where there is none --, so that a call without
    // one reads nothing more than its windows.)
    static constexpr int32_t kWindowFlag = 0x40000000;
};

// Q encoding tables (the kernels' run-time copy): a query row takes Q + the sum over the tables
// of its bucket's row of each, added in fp32 and rounded to Q's type once. With the fused norms
// that is the block's x: its layer norm and its residual take the encoded Q.
struct QrTdmGdpaQEncodings
{
    static constexpr index_t kTables = 5;
    // table t: its first bucket's row of this head, of Q's type (null: no table), and the
    // elements from a bucket's row to the next one's
    const void* table[kTables] = {};
    index_t stride[kTables]    = {};
    // ... and the bucket of each query row, from the batch's first row on
    const int32_t* bucket[kTables] = {};
    // the batch's last query row (a tile's rows past it take that row's buckets: no bucket is
    // read past the batch's)
    index_t last_row = 0;
    // the number of tables given (the first `tables`)
    uint32_t tables = 0;
};

namespace detail {
// (the policies that keep a tile's Q in LDS while the keys rotate: kQKept)
template <typename Policy, typename = void>
struct qr_tdm_gdpa_q_kept : std::false_type
{
};
template <typename Policy>
struct qr_tdm_gdpa_q_kept<Policy, std::void_t<decltype(Policy::kQKept)>>
    : std::bool_constant<Policy::kQKept>
{
};
template <typename Policy, typename = void>
struct qr_tdm_gdpa_head_teams : std::false_type
{
};
template <typename Policy>
struct qr_tdm_gdpa_head_teams<Policy, std::void_t<decltype(Policy::kHeadTeams)>>
    : std::bool_constant<Policy::kHeadTeams>
{
};
} // namespace detail

// GDPA (P = act(scale_s S), no softmax) over several query tiles per workgroup: one software
// pipeline walks the (query tile, key tile) pairs, so the K/V transfers run on across query
// tiles, the next Q tile is staged under the current tile's gemms, and each tile's O is
// stored as its last key tile completes.
//
// With BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy (kTeams > 1) K and V are resident: a trip
// issues and waits for nothing and has no barrier. The workgroup's query tiles are split evenly
// between the teams, and a batch of more keys than the LDS holds is staged a chunk at a time.
template <typename Problem_,
          typename Policy_          = BlockFmhaPipelineQRKSVSTdmGdpaRotatingPolicy,
          typename LdsReadSchedule_ = QrTdmPingPongLdsReadSchedule<>>
struct BlockFmhaPipelineQRKSVSTdmGdpa
    : BlockFmhaPipelineQRKSVSTdmPingPong<Problem_, Policy_, LdsReadSchedule_>
{
    using PingPong = BlockFmhaPipelineQRKSVSTdmPingPong<Problem_, Policy_, LdsReadSchedule_>;
    using Base     = PingPong;

    using typename PingPong::FmhaMask;
    using typename PingPong::KDataType;
    using typename PingPong::Policy;
    using typename PingPong::Problem;
    using typename PingPong::QDataType;
    using typename PingPong::SaccDataType;
    using typename PingPong::SMPLComputeDataType;
    using typename PingPong::VDataType;

    using PingPong::I0;
    using PingPong::I1;
    using PingPong::kK0;
    using PingPong::kK1;
    using PingPong::kM0;
    using PingPong::kN0;
    using PingPong::kN1;
    using PingPong::kNWarp;
    using PingPong::kQKHeaddim;
    using PingPong::kSubQKHeaddim;

    // teams of 4 waves in a workgroup, each with query tiles of its own (resident K / V), or 1
    static constexpr index_t kTeams = Policy::kTeams;
    static constexpr bool kResident = kTeams > 1;
    // the workgroup's threads (FmhaFwdKernel launches kBlockSize)
    static constexpr index_t kBlockSize = PingPong::kBlockSize * kTeams;
    // query tiles a workgroup takes (FmhaFwdKernel sizes the grid by kM0 * kQTilesPerBlock)
    static constexpr bool kQTileLoop = true;
    // (resident: 32, a (batch, head) of 12288 queries a workgroup, K and V staged once for it:
    // the more query tiles a workgroup takes, the fewer times the keys are staged)
    static constexpr index_t kTeamQTiles = kResident ? 32 : 8;
    // a head a team (the pre-norm kernel): the teams take the same query tiles, each its head
    static constexpr bool kHeadTeams         = detail::qr_tdm_gdpa_head_teams<Policy>::value;
    using NormArgs                           = QrTdmGdpaRunArgs; // (RunQTiles')
    using QEncodings                         = QrTdmGdpaQEncodings;
    using PairMask                           = QrTdmGdpaPairMask;
    static constexpr index_t kQTilesPerBlock = kHeadTeams ? kTeamQTiles : kTeamQTiles * kTeams;
    // three workgroups per WGP (the arena takes a third of the LDS), one wave per SIMD each
    // (resident: one workgroup of three teams): the kernel's launch bound holds the registers
    // to three waves per SIMD (without it the kernel's registers allow only two)
    static constexpr index_t kBlockPerCu = 3;
    // the next Q is issued this many trips before a query tile's last (a trip head waits for
    // the transfers of two heads before it, so at three the Q has landed by the last trip's)
    static constexpr index_t kQIssueAhead = 3;
    // how many WMMAs ahead of its WMMA a B-operand read is issued, QK and PV gemm
    // (resident: every read of a gemm ahead of its WMMAs, the tiles being staged)
    // (a head a team with its keys rotating, kQKept: as the rotating kernel)
    static constexpr bool kKvStaged = kResident && !detail::qr_tdm_gdpa_q_kept<Policy>::value;
    // the keys of a batch a workgroup holds staged at a time (0: the keys rotate)
    static constexpr index_t kStagedKeys = [] {
        if constexpr(kKvStaged)
        {
            using Layout = typename Policy::template LdsArenaLayout<Problem>;
            return static_cast<index_t>(Layout::kKSlots * kN0);
        }
        else
            return index_t{0};
    }();
    // K and V resident for the workgroup's teams: a workgroup may take a run of batches and
    // keep the keys staged from one to the next (RunQTiles' keys_staged), batches of
    // up to this many keys (0: no runs)
    static constexpr index_t kBatchRunKeys    = kHeadTeams ? index_t{0} : kStagedKeys;
    static constexpr index_t kQkReadAheadWmma = kKvStaged ? 16 : 8;
    static constexpr index_t kPvReadAheadWmma = kKvStaged ? 16 : 12;

    static_assert(!Base::kIsSoftmax, "qr_tdm_gdpa: GDPA only");
    static_assert(
        [] {
            if constexpr(kResident)
                return Policy::template LdsArenaLayout<Problem>::kTeams == kTeams;
            else
                return true;
        }(),
        "qr_tdm_gdpa: the arena holds a Q / O region a team");
    static_assert(kResident || Policy::template LdsArenaLayout<Problem>::kArenaBytes <=
                                   Policy::template LdsArenaLayout<Problem>::kRotatingArenaBudget,
                  "qr_tdm_gdpa: three workgroups on a WGP");
    // its own main loop: of qr_tdm_pingpong's schedule only the two V buffers carry over
    static_assert(PingPong::kDoubleV && kNWarp == 1, "qr_tdm_gdpa: the double-V 128-row tile");
    static_assert(!FmhaMask::IsMasking, "qr_tdm_gdpa: no mask");

    // Stores a query tile's O: staged in LDS (o_lds) in the O tile's distribution, then copied
    // to o_dram_window with fmha_copy_o_tile_async_from_lds, each wave the rows it staged (so
    // the wave waits on its own LDS writes only). Rows past o_dram_window's tensor are not
    // written. The copy is in flight on return (ASYNCcnt): the caller waits before o_lds is
    // written again.
    template <typename ODramWindow, typename OAccTile>
    CK_TILE_DEVICE static void StoreOTile(ODramWindow& o_dram_window,
                                          const OAccTile& o_acc_tile,
                                          void* o_lds,
                                          bool staged = false)
    {
        using ODataType = remove_cvref_t<typename ODramWindow::DataType>;
        using Layout    = typename Policy::template LdsArenaLayout<Problem>;
        static_assert(Layout::kOVec * sizeof(ODataType) == kFmhaOTileAsyncStoreBytes);
        // (staged: the caller staged the tile already, o_acc_tile is not it)
        if(!staged)
        {
            auto o_lds_view = make_tensor_view<address_space_enum::lds>(
                static_cast<ODataType*>(o_lds),
                make_naive_tensor_descriptor(make_tuple(number<kM0>{}, number<kN1>{}),
                                             make_tuple(number<Layout::kORowStride>{}, number<1>{}),
                                             number<Layout::kOVec>{},
                                             number<1>{}));
            auto o_lds_write_window = make_tile_window(o_lds_view,
                                                       make_tuple(number<kM0>{}, number<kN1>{}),
                                                       {0, 0},
                                                       o_acc_tile.get_tile_distribution());
            store_tile(o_lds_write_window, cast_tile<ODataType>(o_acc_tile));
        }
        const auto& o_view  = o_dram_window.get_bottom_tensor_view();
        const auto& o_desc  = o_view.get_tensor_descriptor();
        const auto o_origin = o_dram_window.get_window_origin();
        const auto o_offset = o_desc.calculate_offset(o_origin);
        // (a team's waves: get_warp_id is the wave's index in its team)
        fmha_copy_o_tile_async_from_lds<kM0,
                                        kN1,
                                        Layout::kORowStride,
                                        PingPong::kBlockSize,
                                        typename OAccTile::StaticTileDistribution::DstrEncode>(
            o_lds,
            o_view.get_buffer_view().p_data_ + o_offset,
            static_cast<index_t>(o_desc.calculate_offset(o_origin + multi_index<2>{1, 0}) -
                                 o_offset),
            o_desc.get_lengths()[number<0>{}] - o_origin[number<0>{}]);
    }

    // FmhaFwdKernel runs RunQTiles (on its untransposed-V path, kQTileLoop) and returns; its
    // one-tile code after that, which it still compiles, takes this instead of qr_tdm_pingpong's
    // main loop. Never run: it traps rather than leave O unwritten.
    static_assert(PingPong::kUsesUntransposedVKernelPath);
    template <typename... Args>
    CK_TILE_DEVICE auto operator()(Args&&...) const
    {
        __builtin_trap();
        return Policy::template GetPVBlockGemm<Problem>().MakeCBlockTile();
    }

    // The activation's constants (attention_activation_lead) go on O, once per query
    // tile, instead of on every score; P is then 2 / scale_s times larger, which a bf16 P holds
    // (fp16 would overflow at much smaller scores, so it takes the factor on P).
    static constexpr bool kActFactorOnO = std::is_same_v<typename Problem::PDataType, bf16_t>;
    // The activation is a kernel argument (QrTdmGdpaRunArgs::activation, an
    // AttentionActivationId). Every activation takes the one form
    // out * g(in * score) (attention_activation), so each has what the tanh GELU
    // has: `in` on the staged K and `out` on the staged V, or `out` on O past a tile's trips.
    static constexpr bool kSelectableActivation = true;
    CK_TILE_HOST_DEVICE static bool TanhGelu(int32_t id)
    {
        return id == static_cast<int32_t>(AttentionActivationId::FAST_GELU) ||
               id == static_cast<int32_t>(AttentionActivationId::GELU_APPROX);
    }
    // Resident K / V are scaled when staged, once a workgroup: K by the activation's
    // `in` and the scores' scale (the scores then come out in the activation's units) and V
    // by its `out` (no pass over O at a query tile's end); see
    // attention_activation. Each is rounded to its type once more. P is then
    // smaller than the activation's value, so either 16-bit type holds it.
    static constexpr bool kPrescaleKV = kResident;

    // A head a team: the teams' sums of this wave's rows, exchanged through LDS. Each team
    // writes its head's partial sums (kSums tensors of a value a row, every lane of a row the
    // same) to its slot of the norm's buffer, and past a barrier adds the other teams'. A
    // query tile's layer norm and its RMS norm have a buffer each (buffer 0: the layer norm's
    // two sums; buffer 1: the RMS norm's one, a buffer of that size): a team writes a buffer
    // again two barriers later, when every team has read it.
    // (team i_team's slot of sum i_sum in the buffer, read and written as `like` is laid out)
    template <typename Like>
    CK_TILE_DEVICE static auto
    RowSumSlot(char* arena, index_t buffer, index_t i_sum, index_t i_team, const Like& like)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        float* const buf =
            reinterpret_cast<float*>(arena + Layout::kNormOffset + buffer * Layout::kNormBufSize);
        auto view =
            make_naive_tensor_view<address_space_enum::lds>(buf + (i_sum * kTeams + i_team) * kM0,
                                                            make_tuple(number<kM0>{}),
                                                            make_tuple(number<1>{}),
                                                            number<1>{},
                                                            number<1>{});
        return make_tile_window(view, make_tuple(number<kM0>{}), {0}, like.get_tile_distribution());
    }
    CK_TILE_DEVICE static index_t OtherTeam(index_t team, index_t d)
    {
        return team + d < kTeams ? team + d : team + d - kTeams;
    }

    template <typename... Sums>
    CK_TILE_DEVICE static void ExchangeRowSums(char* arena, index_t team, Sums&... sums)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        // (the RMS norm's buffer, of one sum; the layer norm's: ExchangeRowMoments)
        static_assert(sizeof...(Sums) == 1 && Layout::kNormSums == 2);
        constexpr index_t buffer = 1;
        index_t i_sum            = 0;
        const auto store         = [&](const auto& sum) {
            auto window = RowSumSlot(arena, buffer, i_sum++, team, sum);
            store_tile(window, sum);
        };
        (store(sums), ...);
        block_sync_lds<0>();
        for(index_t d = 1; d < kTeams; ++d)
        {
            const index_t other = OtherTeam(team, d);
            i_sum               = 0;
            const auto add      = [&](auto& sum) {
                auto window     = RowSumSlot(arena, buffer, i_sum++, other, sum);
                const auto part = load_tile(window);
                tile_elementwise_inout([](auto& a, const auto& b) { a += b; }, sum, part);
            };
            (add(sums), ...);
        }
    }

    // A head a team: `mean` (a head's mean of a row) becomes the row's mean over the heads and
    // `css` (the head's sum of squares about that mean) the row's, the teams exchanging the two
    // as ExchangeRowSums does. With d_team a team's mean less team 0's (inv_heads: 1 / heads):
    //     mean_row = mean_0 + sum(d_team) / heads
    //     css_row  = sum(css_team) + kN1 * (sum(d_team^2) - sum(d_team)^2 / heads)
    // No term is the difference of two nearly equal sums, so the variance stays above 0 on
    // rows whose values are large and differ little. A team past the heads counts as d_team 0
    // (HeadlessTeam); in the default call's copy every team has a head.
    template <bool kDefaultCall, typename Sum>
    CK_TILE_DEVICE static void ExchangeRowMoments(bool_constant<kDefaultCall>,
                                                  char* arena,
                                                  index_t team,
                                                  Sum& mean,
                                                  Sum& css,
                                                  float inv_heads)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        static_assert(Layout::kNormSums >= 2 && kTeams == 3);
        {
            auto mean_slot = RowSumSlot(arena, 0, 0, team, mean);
            auto css_slot  = RowSumSlot(arena, 0, 1, team, css);
            store_tile(mean_slot, mean);
            store_tile(css_slot, css);
        }
        block_sync_lds<0>();
        // the other two teams: team 0 (or, of team 0, team 1) first
        const index_t first   = team == 0 ? 1 : 0;
        const index_t second  = team == 2 ? 1 : 2;
        auto first_slot       = RowSumSlot(arena, 0, 0, first, mean);
        auto second_slot      = RowSumSlot(arena, 0, 0, second, mean);
        auto d0               = load_tile(first_slot);
        auto d1               = load_tile(second_slot);
        auto first_css_slot   = RowSumSlot(arena, 0, 1, first, css);
        auto second_css_slot  = RowSumSlot(arena, 0, 1, second, css);
        const auto first_css  = load_tile(first_css_slot);
        const auto second_css = load_tile(second_css_slot);
        // (`mean`: team 0's)
        if(team != 0)
        {
            const auto own = mean;
            mean           = d0;
            d0             = own;
        }
        // (the other two teams' d_team: 0 of a team past the heads. d0 is team `first`'s, or
        // of a team but team 0 its own, which has a head as it is here)
        [[maybe_unused]] float first_counts  = 1.f;
        [[maybe_unused]] float second_counts = 1.f;
        if constexpr(!kDefaultCall)
        {
            const index_t heads = inv_heads > 0.75f ? 1 : (inv_heads > 0.4f ? 2 : 3);
            first_counts        = team != 0 || first < heads ? 1.f : 0.f;
            second_counts       = second < heads ? 1.f : 0.f;
        }
        tile_elementwise_inout(
            [&](auto& m, auto& a, auto& b, auto& c, const auto& ca, const auto& cb) {
                a -= m;
                b -= m;
                if constexpr(!kDefaultCall)
                {
                    a *= first_counts;
                    b *= second_counts;
                }
                const auto d = a + b;
                m += d * inv_heads;
                c += ca + cb + (a * a + b * b - d * d * inv_heads) * static_cast<float>(kN1);
            },
            mean,
            d0,
            d1,
            css,
            first_css,
            second_css);
    }

    // A team past its workgroup's heads has no work: it leaves 0 in its slots of the norms'
    // buffers, once (no other team writes these slots), and from then on only meets the other teams
    // at the barriers (HeadlessExchange at each norm's exchange).
    template <typename OAccTile>
    CK_TILE_DEVICE static void HeadlessTeam(const OAccTile& o_acc, char* arena, index_t team)
    {
        auto zero = block_tile_reduce<float>(
            o_acc, sequence<1>{}, [](auto e0, auto e1) { return e0 + e1; }, 0.f);
        clear_tile(zero);
        auto mean_slot = RowSumSlot(arena, 0, 0, team, zero);
        auto css_slot  = RowSumSlot(arena, 0, 1, team, zero);
        auto sum_slot  = RowSumSlot(arena, 1, 0, team, zero);
        store_tile(mean_slot, zero);
        store_tile(css_slot, zero);
        store_tile(sum_slot, zero);
    }

    // A cluster of workgroups on a query tile's heads (QrTdmGdpaRunArgs::clustered): the
    // workgroups' sums of this wave's rows of the tile at row0, exchanged through memory.
    // Slot i_float of a row is a float of workgroup i_group's: each workgroup's team 0 writes
    // its own (ClusterPublish, the workgroup's every team has the same), and past the
    // cluster's barrier (ClusterSync) every wave reads every workgroup's. A row past the
    // rows' end has no slot: nothing is written for it, and 0 is read.
    // The slots' loads and stores have system scope: another CU's workgroup reads the sums.
#if defined(__gfx125__)
    static constexpr auto kClusterCoherence = amd_buffer_coherence_enum::SYSTEM_RT;
#else
    static constexpr auto kClusterCoherence = amd_buffer_coherence_enum::slc;
#endif
    struct ClusterSlots
    {
        float* base; // the tile's first row, the first workgroup
        index_t stride;
        index_t group_stride;
        index_t rows; // from the tile's first row on
        index_t groups;
        index_t group;
        float last_group_heads;
        float heads_share;
        float inv_row_heads;
    };
    CK_TILE_DEVICE static ClusterSlots ClusterSlotsOf(char* arena, index_t team, index_t row0)
    {
        ClusterSlots c;
        c.stride       = NormArgOf(arena, team, &QrTdmGdpaRunArgs::exchange_stride);
        c.group_stride = NormArgOf(arena, team, &QrTdmGdpaRunArgs::exchange_group_stride);
        c.base         = NormArgOf(arena, team, &QrTdmGdpaRunArgs::exchange) +
                 static_cast<long_index_t>(row0) * c.stride;
        c.rows             = NormArgOf(arena, team, &QrTdmGdpaRunArgs::rows) - row0;
        c.groups           = NormArgOf(arena, team, &QrTdmGdpaRunArgs::groups);
        c.group            = NormArgOf(arena, team, &QrTdmGdpaRunArgs::group);
        c.last_group_heads = NormArgOf(arena, team, &QrTdmGdpaRunArgs::last_group_heads);
        c.heads_share      = NormArgOf(arena, team, &QrTdmGdpaRunArgs::heads_share);
        c.inv_row_heads    = NormArgOf(arena, team, &QrTdmGdpaRunArgs::inv_row_heads);
        // (the wave's one value each: scalars, the slots' addresses derive from the values)
        return amd_wave_read_first_lane(c);
    }
    // (a workgroup past the cluster's: the last one's slot, which the reader leaves out)
    template <typename Like>
    CK_TILE_DEVICE static auto
    ClusterSlot(const ClusterSlots& c, index_t i_group, index_t i_float, const Like& like)
    {
        auto view = make_naive_tensor_view<address_space_enum::global,
                                           memory_operation_enum::set,
                                           kClusterCoherence>(
            c.base + static_cast<long_index_t>(min(i_group, c.groups - 1)) * c.group_stride +
                i_float,
            make_tuple(c.rows),
            make_tuple(c.stride),
            number<1>{},
            number<1>{});
        return make_tile_window(view, make_tuple(number<kM0>{}), {0}, like.get_tile_distribution());
    }
    template <typename Sum>
    CK_TILE_DEVICE static void
    ClusterPublish(const ClusterSlots& c, index_t team, index_t i_float, const Sum& sum)
    {
        if(team == 0)
        {
            auto slot = ClusterSlot(c, c.group, i_float, sum);
            store_tile(slot, sum);
        }
    }
    // Every workgroup of the cluster has published: this wave's stores done, then the
    // workgroup's barrier and the cluster's. Only a workgroup's first wave waits for the
    // cluster (cluster_barrier), so the workgroup's waves meet at a second, workgroup-only barrier,
    // which that wave reaches when the cluster has arrived.
    CK_TILE_DEVICE static void ClusterSync()
    {
        s_wait_dscnt<0>();
        buffer_store_fence(0);
        cluster_barrier();
        block_sync_lds<0>();
    }
    // a norm's exchange of a team without a head: the teams' barrier, and the cluster's
    CK_TILE_DEVICE static void HeadlessExchange(bool clustered)
    {
        block_sync_lds<0>();
        if(clustered)
            ClusterSync();
    }
    // (the heads of workgroup i_group)
    CK_TILE_DEVICE static float ClusterGroupHeads(const ClusterSlots& c, index_t i_group)
    {
        return i_group + 1 < c.groups ? static_cast<float>(kTeams) : c.last_group_heads;
    }
    // the workgroups whose slots a wave reads at once: a cluster's first ones, then the rest
    // as many at a time (a cluster has up to FmhaFwdKernel::kHeadClusterMax)
    static constexpr index_t kClusterGroupsMax = 4;
    // `mean` and `css` of this workgroup's heads of the rows (ExchangeRowMoments) become the
    // row's over the cluster's every head, as ExchangeRowMoments combines the teams': the
    // workgroups' means less the first workgroup's, a workgroup counting as its heads. css is
    // scaled by heads_share, so that css * inv_heads of this workgroup is the row's variance.
    template <typename Sum>
    CK_TILE_DEVICE static void
    ClusterExchangeMoments(char* arena, index_t team, index_t row0, Sum& mean, Sum& css)
    {
        const ClusterSlots c = ClusterSlotsOf(arena, team, row0);
        ClusterPublish(c, team, 0, mean);
        ClusterPublish(c, team, 1, css);
        ClusterSync();
        // (another workgroup's of the cluster are read; this one's are in registers, and a
        // workgroup past the cluster's is not read: nothing of it counts)
        const Sum own_mean = mean;
        const Sum own_css  = css;
        Sum means[kClusterGroupsMax], csss[kClusterGroupsMax];
        static_for<0, kClusterGroupsMax, 1>{}([&](auto i_group) {
            means[i_group] = own_mean;
            csss[i_group]  = own_css;
            if(i_group < c.groups && i_group != c.group)
            {
                auto mean_slot = ClusterSlot(c, i_group, 0, mean);
                auto css_slot  = ClusterSlot(c, i_group, 1, css);
                means[i_group] = load_tile(mean_slot);
                csss[i_group]  = load_tile(css_slot);
            }
        });
        mean       = means[0];
        css        = csss[0];
        auto sum_d = mean;
        clear_tile(sum_d);
        auto sum_d2 = sum_d;
        static_for<1, kClusterGroupsMax, 1>{}([&](auto i_group) {
            // (a workgroup past the cluster's: no heads, nothing of it counts)
            const bool counts = i_group < c.groups;
            const float heads = counts ? ClusterGroupHeads(c, i_group) : 0.f;
            const float one   = counts ? 1.f : 0.f;
            tile_elementwise_inout(
                [&](auto& a, auto& b, auto& cs, const auto& m, const auto& mg, const auto& cg) {
                    const auto d = (mg - m) * heads;
                    a += d;
                    b += d * (mg - m);
                    cs += cg * one;
                },
                sum_d,
                sum_d2,
                css,
                mean,
                means[i_group],
                csss[i_group]);
        });
        // (the workgroups past the first ones)
        for(index_t g0 = kClusterGroupsMax; g0 < c.groups; g0 += kClusterGroupsMax)
        {
            static_for<0, kClusterGroupsMax, 1>{}([&](auto i) {
                means[i] = own_mean;
                csss[i]  = own_css;
                if(g0 + i < c.groups && g0 + i != c.group)
                {
                    auto mean_slot = ClusterSlot(c, g0 + i, 0, mean);
                    auto css_slot  = ClusterSlot(c, g0 + i, 1, css);
                    means[i]       = load_tile(mean_slot);
                    csss[i]        = load_tile(css_slot);
                }
            });
            static_for<0, kClusterGroupsMax, 1>{}([&](auto i) {
                const bool counts = g0 + i < c.groups;
                const float heads = counts ? ClusterGroupHeads(c, g0 + i) : 0.f;
                const float one   = counts ? 1.f : 0.f;
                tile_elementwise_inout(
                    [&](auto& a, auto& b, auto& cs, const auto& m, const auto& mg, const auto& cg) {
                        const auto d = (mg - m) * heads;
                        a += d;
                        b += d * (mg - m);
                        cs += cg * one;
                    },
                    sum_d,
                    sum_d2,
                    css,
                    mean,
                    means[i],
                    csss[i]);
            });
        }
        tile_elementwise_inout(
            [&](auto& m, auto& cs, const auto& a, const auto& b) {
                m += a * c.inv_row_heads;
                cs = (cs + (b - a * a * c.inv_row_heads) * static_cast<float>(kN1)) * c.heads_share;
            },
            mean,
            css,
            sum_d,
            sum_d2);
    }
    // `sum` of this workgroup's heads of the rows becomes the row's over the cluster's every
    // head, scaled by heads_share (see ClusterExchangeMoments)
    template <typename Sum>
    CK_TILE_DEVICE static void ClusterExchangeSum(char* arena, index_t team, index_t row0, Sum& sum)
    {
        const ClusterSlots c = ClusterSlotsOf(arena, team, row0);
        ClusterPublish(c, team, 2, sum);
        ClusterSync();
        const Sum own = sum;
        Sum sums[kClusterGroupsMax];
        static_for<0, kClusterGroupsMax, 1>{}([&](auto i_group) {
            sums[i_group] = own;
            if(i_group < c.groups && i_group != c.group)
            {
                auto slot     = ClusterSlot(c, i_group, 2, sum);
                sums[i_group] = load_tile(slot);
            }
        });
        sum = sums[0];
        static_for<1, kClusterGroupsMax, 1>{}([&](auto i_group) {
            const float one = i_group < c.groups ? 1.f : 0.f;
            tile_elementwise_inout(
                [&](auto& a, const auto& b) { a += b * one; }, sum, sums[i_group]);
        });
        // (the workgroups past the first ones)
        for(index_t g0 = kClusterGroupsMax; g0 < c.groups; g0 += kClusterGroupsMax)
        {
            static_for<0, kClusterGroupsMax, 1>{}([&](auto i) {
                sums[i] = own;
                if(g0 + i < c.groups && g0 + i != c.group)
                {
                    auto slot = ClusterSlot(c, g0 + i, 2, sum);
                    sums[i]   = load_tile(slot);
                }
            });
            static_for<0, kClusterGroupsMax, 1>{}([&](auto i) {
                const float one = g0 + i < c.groups ? 1.f : 0.f;
                tile_elementwise_inout([&](auto& a, const auto& b) { a += b * one; }, sum, sums[i]);
            });
        }
        tile_elementwise_inout([&](auto& a) { a *= c.heads_share; }, sum);
    }

    // This team's head of this wave's rows, from the head's sum and sum of squares of a row:
    // `sum` becomes the head's mean and `sum_sq` the sum of the squares about that mean, as
    // sum_sq - kN1 * mean^2. That difference is sound while it is kCentredBelow of sum_sq or
    // more (the head's variance that part of its mean square: the difference is then above 0
    // and good to about 2^-16 of its value). A head of large values that differ little is under
    // that: true is returned when any row of the wave is, and the wave then takes the squares
    // about the mean itself, a second pass over its values.
    static constexpr float kCentredBelow = 1.f / 64;
    template <typename Sum>
    CK_TILE_DEVICE static bool HeadMoments(Sum& sum, Sum& sum_sq)
    {
        float worst = -1.f;
        tile_elementwise_inout(
            [&](auto& m, auto& c) {
                const auto q = c;
                m *= 1.f / kN1;
                c -= m * m * static_cast<float>(kN1);
                worst = max(worst, q * kCentredBelow - c);
            },
            sum,
            sum_sq);
#if defined(__gfx125__)
        return __builtin_expect(__builtin_amdgcn_ballot_w32(worst > 0.f) != 0, 0);
#else
        return worst > 0.f;
#endif
    }

    // An fp32 tile's elements two at a time, f(i_row, pair) for the pairs of this lane's row
    // i_row in turn: the pair a packed operation takes where it is (element by element, the
    // compiler pairs the rows' elements instead, each pair moved together first).
    using FloatPair = ext_vector_t<float, 2>;
    template <typename Tile, typename F>
    CK_TILE_DEVICE static void SweepRowPairs(Tile& x, const F& f)
    {
        static_assert(std::is_same_v<typename Tile::DataType, float>);
        constexpr auto spans = Tile::get_distributed_spans();
        index_t i_row        = 0;
        sweep_tile_span(spans[I0], [&](auto idx0) {
            float* even = nullptr;
            sweep_tile_span(spans[I1], [&](auto idx1) {
                float& e = x(make_tuple(idx0, idx1));
                if(even == nullptr)
                    even = &e;
                else
                {
                    FloatPair pair{*even, e};
                    f(i_row, pair);
                    *even = pair[0];
                    e     = pair[1];
                    even  = nullptr;
                }
            });
            ++i_row;
        });
    }
    // a tile of a value a row from a pair's partial sums a row (see SweepRowPairs)
    template <typename Sum, typename Pairs>
    CK_TILE_DEVICE static void AddRowPairs(Sum& sum, const Pairs& pairs)
    {
        auto& buf = sum.get_thread_buffer();
        for(index_t i = 0; i < pairs.size(); ++i)
            buf(i) += pairs[i][0] + pairs[i][1];
    }

    // this wave's rows of a (kM0, kN1) fp32 tile: the sum over a row's columns of f(x), every
    // lane of a row the same
    template <typename Tile, typename F>
    CK_TILE_DEVICE static auto RowSum(Tile& x, const F& f)
    {
        auto sum =
            block_tile_reduce<float>(x, sequence<1>{}, [](float acc, float) { return acc; }, 0.f);
        array<FloatPair, std::remove_reference_t<decltype(sum.get_thread_buffer())>::size()> acc;
        for(index_t i = 0; i < acc.size(); ++i)
            acc(i) = FloatPair{0.f, 0.f};
        SweepRowPairs(x, [&](index_t i_row, const FloatPair& pair) { acc(i_row) += f(pair); });
        AddRowPairs(sum, acc);
        Base::ReduceRowSync(sum, [](auto e0, auto e1) { return e0 + e1; });
        return sum;
    }

    // A head a team: a team's norm arguments stay in LDS between the tiles and are read where
    // a tile's end needs the arguments (in registers, the arguments and the addresses the compiler
    // derives ahead of the loop would not fit beside the trips' operands).
    CK_TILE_DEVICE static void ParkNormArgs(char* arena, index_t team, const QrTdmGdpaRunArgs& norm)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        static_assert(sizeof(QrTdmGdpaRunArgs) <= Layout::kParkBytes);
#if defined(__gfx125__)
        auto* slot = to_lds(reinterpret_cast<QrTdmGdpaRunArgs*>(arena + Layout::kParkOffset +
                                                                team * Layout::kParkBytes));
        *slot      = norm;
        // (a zero the compiler does not know: ParkedZero)
        static_assert(sizeof(QrTdmGdpaRunArgs) + sizeof(float) <= Layout::kParkBytes);
        *to_lds(reinterpret_cast<float*>(arena + Layout::kParkOffset + team * Layout::kParkBytes +
                                         sizeof(QrTdmGdpaRunArgs))) = 0.f;
        s_wait_dscnt<0>();
#else
        ignore = arena;
        ignore = team;
        ignore = norm;
#endif
    }
    // The masked score on the scores (row r, column c of the tile) out of the band
    // diag_lo <= c - r <= diag_hi, as qr_tdm_pingpong's MaskBand takes a mask's band: a score's
    // diagonal c - r is a lane part, the same for all of a thread's scores, plus a constant per
    // register. The lane part less the lower bound is taken once a trip, opaque, so a score
    // takes one unsigned compare against the band's width and a select; left visible, the
    // compiler hoists every score's lane part plus constant out of the loop, a VGPR each.
    template <typename SaccTile>
    CK_TILE_DEVICE static void MaskWindow(SaccTile& s_acc, index_t diag_lo, index_t diag_hi)
    {
        using Dstr           = remove_cvref_t<decltype(s_acc.get_tile_distribution())>;
        constexpr auto spans = SaccTile::get_distributed_spans();
        const auto partition = get_partition_index(Dstr{});
        using Partition      = remove_cvref_t<decltype(partition)>;
        constexpr Partition origin{};
        const auto diagonal = [](auto x) { return x.at(I1) - x.at(I0); };
        // the lane part, from any score
        index_t lane_part = 0;
        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto idx = make_tuple(idx0, idx1);
                constexpr index_t c =
                    diagonal(get_x_indices_from_distributed_indices(Dstr{}, idx, origin));
                lane_part =
                    diagonal(get_x_indices_from_distributed_indices(Dstr{}, idx, partition)) - c;
            });
        });
        index_t lane_rel = lane_part - diag_lo;
#if defined(__gfx125__)
        asm volatile("" : "+v"(lane_rel));
#endif
        const uint32_t width = uint32_t(diag_hi) - uint32_t(diag_lo);
        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto idx = make_tuple(idx0, idx1);
                constexpr index_t c =
                    diagonal(get_x_indices_from_distributed_indices(Dstr{}, idx, origin));
                if(uint32_t(lane_rel + c) > width)
                    s_acc(idx) = type_convert<SaccDataType>(Base::kMaskedScore);
            });
        });
    }
    // The masked score (0) on the scores a mask of pairs leaves out (QrTdmGdpaPairMask).
    // A register of the QK gemm's holds, over the wave's lanes, one score of each of 16 rows
    // for two keys 8 apart: a 32-bit word with a bit a lane (the first key's rows, then the
    // other's) clears it by one select, the word a scalar (no vector register, no compare).
    // kept(group, key): that word for the tile's rows 16 * group .. + 15 and the key tile's
    // keys key and key + 8.
    template <typename SaccTile, typename Kept>
    CK_TILE_DEVICE static void MaskLanes(SaccTile& s_acc, const Kept& kept)
    {
#if defined(__gfx125__)
        using Dstr           = remove_cvref_t<decltype(s_acc.get_tile_distribution())>;
        constexpr auto spans = SaccTile::get_distributed_spans();
        const auto partition = get_partition_index(Dstr{});
        using Partition      = remove_cvref_t<decltype(partition)>;
        constexpr Partition origin{};
        constexpr index_t kRows = 16; // rows a word (a lane each, twice)
        static_assert(Base::kMaskedScore == 0.f && get_warp_size() == 32);
        // the wave's first 16 rows of the tile (the first lane's row), from any score
        index_t lane_row = 0;
        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto idx = make_tuple(idx0, idx1);
                constexpr auto c   = get_x_indices_from_distributed_indices(Dstr{}, idx, origin);
                lane_row = get_x_indices_from_distributed_indices(Dstr{}, idx, partition).at(I0) -
                           c.at(I0);
            });
        });
        // (a value the compiler does not see through: the wave's rows do not change, and it
        // would otherwise keep the rows in a register over the loops -- one more scalar over
        // every trip, see the trip)
        asm volatile("" : "+v"(lane_row));
        const index_t wave_group = amd_wave_read_first_lane(lane_row) / kRows;
        sweep_tile_span(spans[I0], [&](auto idx0) {
            sweep_tile_span(spans[I1], [&](auto idx1) {
                constexpr auto idx = make_tuple(idx0, idx1);
                constexpr auto c   = get_x_indices_from_distributed_indices(Dstr{}, idx, origin);
                // (a register's rows: a block of 16 of the wave's; its keys: one of the first
                // 8 of a half of the key tile in the lanes' first half, 8 further in the other)
                static_assert(c.at(I0) % kRows == 0 && c.at(I0) < kM0 && c.at(I1) < kN0 &&
                              c.at(I1) % 16 < 8 && kN0 == 32);
                const uint32_t word = kept(wave_group + c.at(I0) / kRows, c.at(I1));
                auto& score         = s_acc(idx);
                asm volatile("v_cndmask_b32 %[x], 0, %[x], %[m]" : [x] "+v"(score) : [m] "s"(word));
            });
        });
#else
        ignore = s_acc;
        ignore = kept;
#endif
    }
    // ... a bit mask's: words, the record's words of the tile's first 16 queries and the key
    // tile; group_stride: the words from 16 queries to the next 16 (read-only memory for the
    // kernel: scalar loads).
    template <typename SaccTile>
    CK_TILE_DEVICE static void
    MaskBits(SaccTile& s_acc, const uint32_t* words, index_t group_stride)
    {
        const auto* const record = cast_pointer_to_constant_address_space(words);
        MaskLanes(s_acc, [&](index_t group, index_t key) {
            return record[group * group_stride + (key / 16) * 8 + key % 8];
        });
    }
    // ... a context's (QrTdmGdpaPairMask::context), for the query tile whose first row is the
    // batch's row row0 and the key tile whose first key is k_start.
    template <typename SaccTile>
    CK_TILE_DEVICE static void
    MaskContext(SaccTile& s_acc, index_t row0, index_t k_start, uint32_t context)
    {
        const index_t c   = static_cast<index_t>(context & QrTdmGdpaPairMask::kNoContext);
        const bool causal = (context & QrTdmGdpaPairMask::kContextCausal) != 0;
        const bool self   = (context & QrTdmGdpaPairMask::kTargetSelf) != 0;
        // (16 rows from row on, one key: a key of the context is kept by the rows from its
        // own position on, or by every row; a key past it by the row at its position)
        const auto rows = [&](index_t row, index_t key) -> uint32_t {
            const index_t d = key - row;
            if(key < c)
                return !causal || d <= 0 ? 0xffffu : d >= 16 ? 0u : (0xffffu << d) & 0xffffu;
            return self && d >= 0 && d < 16 ? 1u << d : 0u;
        };
        MaskLanes(s_acc, [&](index_t group, index_t key) {
            const index_t row = row0 + group * 16;
            return rows(row, k_start + key) | (rows(row, k_start + key + 8) << 16);
        });
    }
    // (... the key tiles ahead of the first one a context masks a pair of, for the query tile
    // from row0 on: the tiles of context keys every row of the tile keeps)
    CK_TILE_DEVICE static index_t ContextPlainTiles(uint32_t context, index_t row0)
    {
        const index_t c = static_cast<index_t>(context & QrTdmGdpaPairMask::kNoContext);
        index_t whole   = c / kN0;
        if((context & QrTdmGdpaPairMask::kContextCausal) != 0 && row0 < c)
            whole = min(whole, (row0 + 1) / kN0);
        return whole;
    }
    // (the query tile of a team's trips, parked for the trips that mask: see the trip)
    CK_TILE_DEVICE static void ParkTile(char* arena, index_t team, index_t i_q)
    {
#if defined(__gfx125__)
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        static_assert(sizeof(QrTdmGdpaRunArgs) + sizeof(float) + sizeof(index_t) <=
                      Layout::kParkBytes);
        *to_lds(reinterpret_cast<index_t*>(arena + Layout::kParkOffset + team * Layout::kParkBytes +
                                           sizeof(QrTdmGdpaRunArgs) + sizeof(float))) = i_q;
#else
        ignore = arena;
        ignore = team;
        ignore = i_q;
#endif
    }
    CK_TILE_DEVICE static index_t ParkedTile(char* arena, index_t team)
    {
#if defined(__gfx125__)
        using Layout                    = typename Policy::template LdsArenaLayout<Problem>;
        const volatile auto* const tile = to_lds(
            reinterpret_cast<index_t*>(arena + Layout::kParkOffset + team * Layout::kParkBytes +
                                       sizeof(QrTdmGdpaRunArgs) + sizeof(float)));
        return *tile;
#else
        ignore = arena;
        ignore = team;
        return 0;
#endif
    }
    // 0, read from LDS (see SwapQO)
    CK_TILE_DEVICE static float ParkedZero(char* arena, index_t team)
    {
#if defined(__gfx125__)
        using Layout                    = typename Policy::template LdsArenaLayout<Problem>;
        const volatile auto* const zero = to_lds(reinterpret_cast<float*>(
            arena + Layout::kParkOffset + team * Layout::kParkBytes + sizeof(QrTdmGdpaRunArgs)));
        return *zero;
#else
        ignore = arena;
        ignore = team;
        return 0.f;
#endif
    }
    // one of the norm arguments parked (volatile: a read each time, never the value parked).
    // The scalars no address is derived from (the two eps, inv_heads, head_counts) are not read
    // here: these scalars stay in registers.
    template <typename T>
    CK_TILE_DEVICE static T NormArgOf(char* arena, index_t team, T QrTdmGdpaRunArgs::*arg)
    {
#if defined(__gfx125__)
        using Layout              = typename Policy::template LdsArenaLayout<Problem>;
        const volatile auto* slot = to_lds(reinterpret_cast<QrTdmGdpaRunArgs*>(
            arena + Layout::kParkOffset + team * Layout::kParkBytes));
        return slot->*arg;
#else
        ignore = arena;
        ignore = team;
        ignore = arg;
        return T{};
#endif
    }

    // Two bf16 of a 32-bit word as fp32, each the high half of its fp32: a shift and a mask.
    // opaque: the word is one the compiler does not see through (where it otherwise moves the
    // low element to a register of its own first; the word then stays in a register).
    CK_TILE_DEVICE static void
    Bf16PairAsFloat(uint32_t pair, float& low, float& high, [[maybe_unused]] bool opaque = false)
    {
#if defined(__gfx125__)
        if(opaque)
            __asm__ volatile("" : "+v"(pair));
#endif
        low  = bit_cast<float>(pair << 16);
        high = bit_cast<float>(pair & 0xffff0000u);
    }

    // A head a team: the team's first wave copies its head's norm columns to LDS (set: the RMS
    // norm's weights, the layer norm's weights, its bias; `absent` each without the columns), where
    // the norms read the columns with a slice's Q or O: no load from memory between two tiles. The
    // workgroup's next barrier publishes the columns.
    static constexpr index_t kRmsWeightSet = 0;
    static constexpr index_t kLnWeightSet  = 1;
    static constexpr index_t kLnBiasSet    = 2;
    CK_TILE_DEVICE static void
    ParkNormColumns(char* arena, index_t team, index_t set, const void* weights, float absent)
    {
#if defined(__gfx125__)
        using Layout    = typename Policy::template LdsArenaLayout<Problem>;
        using ODataType = typename Problem::ODataType;
        using Vec       = ext_vector_t<ODataType, kNormLaneN>;
        static_assert(kN1 / kNormLaneN <= get_warp_size());
        const index_t lane = get_lane_id();
        if(get_warp_id() == 0 && lane < kN1 / kNormLaneN)
        {
            Vec v{};
            for(index_t j = 0; j < kNormLaneN; ++j)
                v[j] = weights == nullptr
                           ? type_convert<ODataType>(absent)
                           : static_cast<const ODataType*>(weights)[lane * kNormLaneN + j];
            auto* slot = to_lds(reinterpret_cast<Vec*>(arena + Layout::kWeightOffset +
                                                       (team * Layout::kWeightSets + set) *
                                                           Layout::kWeightBytes)) +
                         lane;
            *slot = v;
            s_wait_dscnt<0>();
        }
#else
        ignore = arena;
        ignore = team;
        ignore = set;
        ignore = weights;
        ignore = absent;
#endif
    }
    // the parked columns (set) of this lane's kNormLaneN columns of slice s, as
    // parked (the read alone, so that a slice's may be issued ahead of its use) ...
    CK_TILE_DEVICE static auto
    ParkedNormColumnsRaw(char* arena, index_t team, index_t set, index_t s)
    {
        using NormColumnsVec = ext_vector_t<typename Problem::ODataType, kNormLaneN>;
#if defined(__gfx125__)
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        const volatile auto* slot =
            to_lds(reinterpret_cast<NormColumnsVec*>(arena + Layout::kWeightOffset +
                                                     (team * Layout::kWeightSets + set) *
                                                         Layout::kWeightBytes)) +
            (s * kNormSliceN + SliceColumn()) / kNormLaneN;
        const NormColumnsVec v = *slot;
        return v;
#else
        ignore = arena;
        ignore = team;
        ignore = set;
        ignore = s;
        return NormColumnsVec{};
#endif
    }
    // ... and as fp32
    template <typename NormColumnsVec>
    CK_TILE_DEVICE static auto NormColumnsAsFloat(const NormColumnsVec& v)
    {
        array<float, kNormLaneN> columns;
#if defined(__gfx125__)
        using ODataType = typename Problem::ODataType;
        if constexpr(std::is_same_v<ODataType, bf16_t> && kNormLaneN % 2 == 0)
        {
            for(index_t j = 0; j < kNormLaneN; j += 2)
            {
                uint32_t pair;
                __builtin_memcpy(
                    &pair, reinterpret_cast<const char*>(&v) + j * sizeof(ODataType), sizeof(pair));
                Bf16PairAsFloat(pair, columns(j), columns(j + 1));
            }
        }
        else
        {
            for(index_t j = 0; j < kNormLaneN; ++j)
                columns(j) = type_convert<float>(v[j]);
        }
#else
        ignore = v;
        static_for<0, kNormLaneN, 1>{}([&](auto j) { columns(j) = 1.f; });
#endif
        return columns;
    }
    CK_TILE_DEVICE static auto ParkedNormColumns(char* arena, index_t team, index_t set, index_t s)
    {
        return NormColumnsAsFloat(ParkedNormColumnsRaw(arena, team, set, s));
    }
    // A head a team: the norms read and write this wave's rows of Q's region as O's rows, a
    // slice of kNormSliceN columns at a time (a tile's worth of registers would not fit beside
    // o_acc).
    static constexpr index_t kNormSliceN = 16;
    // The columns of a slice a lane holds: kNormLaneN in a row, from SliceColumn()
    // on (an O tile's lanes take a WMMA output block's 16 rows in turn, its two halves of
    // lanes the block's two halves of columns), in the order a row's elements are swept.
    static constexpr index_t kNormLaneN = kNormSliceN / 2;
    CK_TILE_DEVICE static index_t SliceColumn() { return (get_lane_id() >> 4) * kNormLaneN; }
    // a tile as fp32 (bf16: two elements a 32-bit word, Bf16PairAsFloat)
    template <typename Tile>
    CK_TILE_DEVICE static auto TileAsFloat(const Tile& x, bool opaque = false)
    {
        if constexpr(std::is_same_v<typename Tile::DataType, bf16_t>)
        {
            auto y            = make_static_distributed_tensor<float>(x.get_tile_distribution());
            const auto& x_buf = x.get_thread_buffer();
            auto& y_buf       = y.get_thread_buffer();
            constexpr index_t kElements = std::remove_reference_t<decltype(x_buf)>::size();
            static_assert(kElements % 2 == 0);
            for(index_t i = 0; i < kElements; i += 2)
            {
                uint32_t pair;
                __builtin_memcpy(&pair, &x_buf[i], sizeof(pair));
                Bf16PairAsFloat(pair, y_buf(i), y_buf(i + 1), opaque);
            }
            return y;
        }
        else
            return cast_tile<float>(x);
    }

    // A head a team, past a query tile's trips: o_acc (this team's head of GDPA(Q', K, V), on
    // its Q residual, o_factor of O still to take) takes the RMS norm over the row's every
    // head (its weight: SwapQO). The factor goes into a row's 1 / rms, not over the tile.
    template <bool kDefaultCall, typename OAccTile>
    CK_TILE_DEVICE static void FusedRmsNorm(bool_constant<kDefaultCall>,
                                            OAccTile& o_acc,
                                            char* arena,
                                            index_t team,
                                            index_t row0,
                                            float o_factor,
                                            const QrTdmGdpaRunArgs& norm)
    {
        constexpr auto o_spans = OAccTile::get_distributed_spans();
        auto sum_sq            = RowSum(o_acc, [](auto x) { return x * x; });
        // A team past the heads adds nothing. O's factor: the default call's teams have the one
        // (it goes on the rows' sum); another call's may differ, as the teams' activations may,
        // and each takes its own into its sums.
        if constexpr(kDefaultCall)
        {
            if(!norm.head_counts)
                clear_tile(sum_sq);
        }
        else
        {
            const float in_o = norm.head_counts ? o_factor * o_factor : 0.f;
            tile_elementwise_inout([&](auto& r) { r *= in_o; }, sum_sq);
        }
        ExchangeRowSums(arena, team, sum_sq);
        if(norm.clustered)
            ClusterExchangeSum(arena, team, row0, sum_sq);
        // a row's 1 / rms
        const float eps = norm.rms_norm_eps;
        const float mean_factor =
            (kDefaultCall ? o_factor * o_factor : 1.f) * norm.inv_heads * (1.f / kN1);
        tile_elementwise_inout(
            [&](auto& r) { r = __builtin_amdgcn_rsqf(r * mean_factor + eps) * o_factor; }, sum_sq);
        sweep_tile_span(o_spans[I0], [&](auto idx0) {
            constexpr auto i_idx = make_tuple(idx0);
            sweep_tile_span(o_spans[I1], [&](auto idx1) {
                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                o_acc(i_j_idx) *= sum_sq[i_idx];
            });
        });
    }

    // A head a team, kLayerNorm: this wave's rows of the next Q in LDS become LayerNorm(Q) over
    // the row's every head, rounded to Q's type (the QK gemm and the Q residual read the rows).
    template <bool kDefaultCall, typename OAccTile, typename QLdsView>
    CK_TILE_DEVICE static void FusedLayerNorm(bool_constant<kDefaultCall>,
                                              const OAccTile& o_acc,
                                              QLdsView& q_lds_view,
                                              char* arena,
                                              index_t team,
                                              index_t row0,
                                              const QrTdmGdpaRunArgs& norm)
    {
        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };
        // this team's head of a row: its sum and sum of squares, a slice at a time
        auto sum    = block_tile_reduce<float>(o_acc, sequence<1>{}, f_sum, 0.f);
        auto sum_sq = sum;
        clear_tile(sum);
        clear_tile(sum_sq);
        array<FloatPair, std::remove_reference_t<decltype(sum.get_thread_buffer())>::size()>
            pair_sum, pair_sum_sq;
        for(index_t i = 0; i < pair_sum.size(); ++i)
            pair_sum(i) = pair_sum_sq(i) = FloatPair{0.f, 0.f};
        const auto slice_window = [&](auto s) {
            constexpr index_t n0 = s * kNormSliceN;
            const auto like =
                get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
            return make_tile_window(q_lds_view,
                                    make_tuple(number<kM0>{}, number<kNormSliceN>{}),
                                    {0, n0},
                                    like.get_tile_distribution());
        };
        // (a slice read a slice ahead of its use)
        auto sum_ahead = load_tile(slice_window(number<0>{}));
        static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
            const auto q_raw = sum_ahead;
            if constexpr(s + 1 < kN1 / kNormSliceN)
                sum_ahead = load_tile(slice_window(number<s + 1>{}));
            auto q = TileAsFloat(q_raw, true);
            // (a slice has the tile's rows)
            SweepRowPairs(q, [&](index_t i_row, const FloatPair& pair) {
                pair_sum(i_row) += pair;
                pair_sum_sq(i_row) += pair * pair;
            });
        });
        AddRowPairs(sum, pair_sum);
        AddRowPairs(sum_sq, pair_sum_sq);
        Base::ReduceRowSync(sum, f_sum);
        Base::ReduceRowSync(sum_sq, f_sum);
        // ... its mean and the squares about it (HeadMoments): a second pass where a row asks
        if(HeadMoments(sum, sum_sq))
        {
            for(index_t i = 0; i < pair_sum.size(); ++i)
                pair_sum(i) = FloatPair{0.f, 0.f};
            static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
                auto window      = slice_window(s);
                auto q           = TileAsFloat(load_tile(window), true);
                const auto& mean = sum.get_thread_buffer();
                SweepRowPairs(q, [&](index_t i_row, const FloatPair& pair) {
                    const FloatPair d = pair - mean[i_row];
                    pair_sum(i_row) += d * d;
                });
            });
            clear_tile(sum_sq);
            AddRowPairs(sum_sq, pair_sum);
            Base::ReduceRowSync(sum_sq, f_sum);
        }
        // (a team past the heads adds nothing)
        if(!norm.head_counts)
            clear_tile(sum_sq);
        ExchangeRowMoments(bool_constant<kDefaultCall>{}, arena, team, sum, sum_sq, norm.inv_heads);
        if(norm.clustered)
            ClusterExchangeMoments(arena, team, row0, sum, sum_sq);
        const float eps   = norm.layernorm_eps;
        const float inv_n = norm.inv_heads * (1.f / kN1);
        // a row's 1 / std (sum_sq) and -mean / std (sum), and (x - mean) / std a fused
        // multiply-add an element
        tile_elementwise_inout(
            [&](auto& m, auto& r) {
                r = __builtin_amdgcn_rsqf(r * inv_n + eps);
                m *= -r;
            },
            sum,
            sum_sq);
        // (A slice with the lane's columns of the slice and the parked weights and bias: the three
        // read at once, a slice ahead of its use, so that a slice waits for no read.)
        auto q_ahead      = load_tile(slice_window(number<0>{}));
        auto weight_ahead = ParkedNormColumnsRaw(arena, team, kLnWeightSet, 0);
        auto bias_ahead   = ParkedNormColumnsRaw(arena, team, kLnBiasSet, 0);
        static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
            auto window         = slice_window(s);
            const auto q_raw    = q_ahead;
            const auto weight_v = weight_ahead;
            const auto bias_v   = bias_ahead;
            if constexpr(s + 1 < kN1 / kNormSliceN)
            {
                q_ahead      = load_tile(slice_window(number<s + 1>{}));
                weight_ahead = ParkedNormColumnsRaw(arena, team, kLnWeightSet, s + 1);
                bias_ahead   = ParkedNormColumnsRaw(arena, team, kLnBiasSet, s + 1);
            }
            const auto weight    = NormColumnsAsFloat(weight_v);
            const auto bias      = NormColumnsAsFloat(bias_v);
            auto q               = TileAsFloat(q_raw, true);
            constexpr auto spans = decltype(q)::get_distributed_spans();

            const auto& scale = sum_sq.get_thread_buffer();
            const auto& shift = sum.get_thread_buffer();
            SweepRowPairs(q, [&](index_t i_row, FloatPair& pair) {
                pair = pair * scale[i_row] + shift[i_row];
            });
            sweep_tile_span(spans[I0], [&](auto idx0) {
                index_t j = 0;
                sweep_tile_span(spans[I1], [&](auto idx1) {
                    constexpr auto i_j_idx = make_tuple(idx0, idx1);
                    q(i_j_idx)             = q[i_j_idx] * weight[j] + bias[j];
                    ++j;
                });
            });

            store_tile(window, cast_tile<QDataType>(q));
        });
    }

    // A head a team: this wave's rows of Q's region hold the next tile's Q' (have_next) and take
    // the tile done (store_o: o_acc with its norm's weight, rounded to O's type; staged for
    // StoreOTile's copy), while o_acc starts the next tile at its Q residual (Q' / o_factor,
    // o_factor what O takes past its trips). A slice at a time, each O slice written once its
    // Q is read.
    template <typename OAccTile, typename QLdsView>
    CK_TILE_DEVICE static void SwapQO(OAccTile& o_acc,
                                      QLdsView& q_lds_view,
                                      char* arena,
                                      index_t team,
                                      float o_factor,
                                      bool store_o,
                                      bool have_next)
    {
        using ODataType = typename Problem::ODataType;
        static_assert(std::is_same_v<QDataType, ODataType>);
        // o_acc starts at Q' * start
        const float start     = [&]() { return 1.f / o_factor; }();
        const auto swap_slice = [&](auto s) {
            constexpr index_t n0 = s * kNormSliceN;
            auto o_slice =
                get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
            auto window = make_tile_window(q_lds_view,
                                           make_tuple(number<kM0>{}, number<kNormSliceN>{}),
                                           {0, n0},
                                           o_slice.get_tile_distribution());
            auto q = make_static_distributed_tensor<QDataType>(o_slice.get_tile_distribution());
            if(have_next)
                q = load_tile(window);
            if(store_o)
            {
                {
                    // (the parked weights of the lane's columns of the slice)
                    const auto weight    = ParkedNormColumns(arena, team, kRmsWeightSet, s);
                    constexpr auto spans = decltype(o_slice)::get_distributed_spans();
                    sweep_tile_span(spans[I0], [&](auto idx0) {
                        index_t j = 0;
                        sweep_tile_span(spans[I1], [&](auto idx1) {
                            o_slice(make_tuple(idx0, idx1)) *= weight[j];
                            ++j;
                        });
                    });
                }
                store_tile(window, cast_tile<QDataType>(o_slice));
            }
            if(have_next)
            {
                const auto q_f32 = TileAsFloat(q);
                tile_elementwise_inout(
                    [&](auto& o, const auto& e) { o = e * start; }, o_slice, q_f32);
                set_slice_tile(
                    o_acc, o_slice, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
            }
        };
        static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) { swap_slice(s); });
    }

    // Q kept: a key block's columns of the next tile's QK registers from its two slices of Q'
    // (c0, c1: this wave's rows of kNormSliceN columns each, as O's rows, of Q's type). A lane
    // holds a row's same columns in both: of a slice half of the columns, of the QK registers'
    // block that half of each of the block's two slices, the first slice's ahead (the QK
    // gemm's A operand takes K as <halves of a block, halves of lanes, columns>). So the
    // registers are the two slices' in turn, unchanged.
    template <typename QBlock, typename Slice>
    CK_TILE_DEVICE static void QBlockOfSlices(QBlock& q_block, const Slice& c0, const Slice& c1)
    {
        auto& a                = q_block.get_thread_buffer();
        const auto& b0         = c0.get_thread_buffer();
        const auto& b1         = c1.get_thread_buffer();
        constexpr index_t kA   = std::remove_reference_t<decltype(a)>::size();
        constexpr index_t kC   = std::remove_reference_t<decltype(b0)>::size();
        constexpr index_t kRow = kNormLaneN; // a slice's elements a row of a lane
        static_assert(kA == 2 * kC && kC % kRow == 0);
        for(index_t m = 0; m < kC / kRow; ++m)
            for(index_t e = 0; e < kRow; ++e)
            {
                a(m * 2 * kRow + e)        = b0[m * kRow + e];
                a(m * 2 * kRow + kRow + e) = b1[m * kRow + e];
            }
    }

    // Q kept, a tile's trips and RMS norm done: O = round(o_acc * weight + Q), each
    // slice over this wave's rows of the tile's Q (x: its region), staged there for
    // StoreOTile's copy. Without a residual, O = round(o_acc * weight).
    template <typename OAccTile>
    CK_TILE_DEVICE static void
    StoreOverQ(const OAccTile& o_acc, QDataType* x, char* arena, index_t team)
    {
        using ODataType = typename Problem::ODataType;
        static_assert(std::is_same_v<QDataType, ODataType>);
        auto view = make_tensor_view<address_space_enum::lds>(
            x, Policy::template MakeQLdsBlockDescriptor<Problem>());
        const auto slice_window = [&](auto s) {
            constexpr index_t n0 = s * kNormSliceN;
            const auto like =
                get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
            return make_tile_window(view,
                                    make_tuple(number<kM0>{}, number<kNormSliceN>{}),
                                    {0, n0},
                                    like.get_tile_distribution());
        };
        // (a slice's parked weights and its rows of Q, the residual: read a slice ahead of
        // use)
        const auto store_slices = [&](auto with_residual) {
            auto weight_ahead = ParkedNormColumnsRaw(arena, team, kRmsWeightSet, 0);
            auto x_ahead      = make_static_distributed_tensor<QDataType>(
                slice_window(number<0>{}).get_tile_distribution());
            if constexpr(with_residual)
                x_ahead = load_tile(slice_window(number<0>{}));
            static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
                constexpr index_t n0 = s * kNormSliceN;
                auto o_slice =
                    get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
                auto window         = slice_window(s);
                const auto weight_v = weight_ahead;
                const auto x_slice  = x_ahead;
                if constexpr(s + 1 < kN1 / kNormSliceN)
                {
                    weight_ahead = ParkedNormColumnsRaw(arena, team, kRmsWeightSet, s + 1);
                    if constexpr(with_residual)
                        x_ahead = load_tile(slice_window(number<s + 1>{}));
                }
                const auto weight    = NormColumnsAsFloat(weight_v);
                constexpr auto spans = decltype(o_slice)::get_distributed_spans();
                sweep_tile_span(spans[I0], [&](auto idx0) {
                    index_t j = 0;
                    sweep_tile_span(spans[I1], [&](auto idx1) {
                        o_slice(make_tuple(idx0, idx1)) *= weight[j];
                        ++j;
                    });
                });
                if constexpr(with_residual)
                {
                    const auto r = TileAsFloat(x_slice);
                    tile_elementwise_inout([](auto& o, const auto& e) { o += e; }, o_slice, r);
                }
                store_tile(window, cast_tile<QDataType>(o_slice));
            });
        };
        // (a call without a residual takes these instances too, for the end of a tile: a
        // path of its own)
        if(NormArgOf(arena, team, &QrTdmGdpaRunArgs::residual))
            store_slices(bool_constant<true>{});
        else
            store_slices(bool_constant<false>{});
        s_wait_dscnt<0>();
    }

    // Q kept, the next tile's Q landed in x and o_acc free: o_acc takes this wave's rows of Q,
    // the layer norm over the row's every head (kLayerNorm; in registers, Q stays as it is in
    // LDS), and starts the tile at Q' * start (see SwapQO); q_tile, the QK gemm's
    // registers, is Q' too.
    template <bool kDefaultCall, typename OAccTile, typename QTile>
    CK_TILE_DEVICE static void BeginOverQ(bool_constant<kDefaultCall>,
                                          OAccTile& o_acc,
                                          QTile& q_tile,
                                          QDataType* x,
                                          char* arena,
                                          index_t team,
                                          index_t row0,
                                          float o_factor,
                                          const QrTdmGdpaRunArgs& norm)
    {
        const float start = [&]() { return 1.f / o_factor; }();
        auto view         = make_tensor_view<address_space_enum::lds>(
            x, Policy::template MakeQLdsBlockDescriptor<Problem>());
        const auto slice_window = [&](auto s) {
            constexpr index_t n0 = s * kNormSliceN;
            const auto like =
                get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
            return make_tile_window(view,
                                    make_tuple(number<kM0>{}, number<kNormSliceN>{}),
                                    {0, n0},
                                    like.get_tile_distribution());
        };
        const auto set_slice = [&](auto s, const auto& slice) {
            constexpr index_t n0 = s * kNormSliceN;
            set_slice_tile(o_acc, slice, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
        };
        constexpr index_t kBlockSlices = kK0 / kNormSliceN;
        static_assert(kSubQKHeaddim == kN1 && kBlockSlices == 2);
        // a key block of the QK registers from its slices c0 and c1 of Q'
        const auto set_q_block = [&](auto b, const auto& c0, const auto& c1) {
            constexpr index_t k0 = b * kK0;
            auto q_block = get_slice_tile(q_tile, sequence<0, k0>{}, sequence<kM0, k0 + kK0>{});
            QBlockOfSlices(q_block, c0, c1);
            set_slice_tile(q_tile, q_block, sequence<0, k0>{}, sequence<kM0, k0 + kK0>{});
        };

        const auto f_sum = [](auto e0, auto e1) { return e0 + e1; };
        // (a slice read a slice ahead of its use)
        auto x_ahead = load_tile(slice_window(number<0>{}));
        static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
            const auto x_slice = x_ahead;
            if constexpr(s + 1 < kN1 / kNormSliceN)
                x_ahead = load_tile(slice_window(number<s + 1>{}));
            set_slice(s, TileAsFloat(x_slice, true));
        });
        // this team's head of a row: its sum and sum of squares, then its mean and the squares
        // about it (HeadMoments; a second pass where a row asks)
        auto sum    = block_tile_reduce<float>(o_acc, sequence<1>{}, f_sum, 0.f);
        auto sum_sq = sum;
        clear_tile(sum);
        clear_tile(sum_sq);
        array<FloatPair, std::remove_reference_t<decltype(sum.get_thread_buffer())>::size()>
            pair_sum, pair_sum_sq;
        for(index_t i = 0; i < pair_sum.size(); ++i)
            pair_sum(i) = pair_sum_sq(i) = FloatPair{0.f, 0.f};
        SweepRowPairs(o_acc, [&](index_t i_row, const FloatPair& pair) {
            pair_sum(i_row) += pair;
            pair_sum_sq(i_row) += pair * pair;
        });
        AddRowPairs(sum, pair_sum);
        AddRowPairs(sum_sq, pair_sum_sq);
        Base::ReduceRowSync(sum, f_sum);
        Base::ReduceRowSync(sum_sq, f_sum);
        if(HeadMoments(sum, sum_sq))
        {
            for(index_t i = 0; i < pair_sum.size(); ++i)
                pair_sum(i) = FloatPair{0.f, 0.f};
            const auto& mean = sum.get_thread_buffer();
            SweepRowPairs(o_acc, [&](index_t i_row, const FloatPair& pair) {
                const FloatPair d = pair - mean[i_row];
                pair_sum(i_row) += d * d;
            });
            clear_tile(sum_sq);
            AddRowPairs(sum_sq, pair_sum);
            Base::ReduceRowSync(sum_sq, f_sum);
        }
        if(!norm.head_counts)
            clear_tile(sum_sq);
        ExchangeRowMoments(bool_constant<kDefaultCall>{}, arena, team, sum, sum_sq, norm.inv_heads);
        if(norm.clustered)
            ClusterExchangeMoments(arena, team, row0, sum, sum_sq);
        const float eps   = norm.layernorm_eps;
        const float inv_n = norm.inv_heads * (1.f / kN1);
        tile_elementwise_inout(
            [&](auto& m, auto& r) {
                r = __builtin_amdgcn_rsqf(r * inv_n + eps);
                m *= -r;
            },
            sum,
            sum_sq);
        const auto& scale = sum_sq.get_thread_buffer();
        const auto& shift = sum.get_thread_buffer();
        SweepRowPairs(o_acc, [&](index_t i_row, FloatPair& pair) {
            pair = pair * scale[i_row] + shift[i_row];
        });
        // Q' rounded to Q's type: the QK registers a key block, o_acc its slices. With weights
        // or a bias, the lane's columns' of a slice go on it here (parked; a slice's read a
        // slice ahead of its use); a call without weights or bias has a path of its own.
        const auto round_tile = [&](auto with_columns) {
            auto weight_ahead = ParkedNormColumnsRaw(arena, team, kLnWeightSet, 0);
            auto bias_ahead   = ParkedNormColumnsRaw(arena, team, kLnBiasSet, 0);
            static_for<0, kN1 / kK0, 1>{}([&](auto b) {
                const auto round_slice = [&](auto s) {
                    constexpr index_t n0 = s * kNormSliceN;
                    auto o_slice =
                        get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
                    if constexpr(with_columns)
                    {
                        const auto weight_v = weight_ahead;
                        const auto bias_v   = bias_ahead;
                        if constexpr(s + 1 < kN1 / kNormSliceN)
                        {
                            weight_ahead = ParkedNormColumnsRaw(arena, team, kLnWeightSet, s + 1);
                            bias_ahead   = ParkedNormColumnsRaw(arena, team, kLnBiasSet, s + 1);
                        }
                        const auto weight    = NormColumnsAsFloat(weight_v);
                        const auto bias      = NormColumnsAsFloat(bias_v);
                        constexpr auto spans = decltype(o_slice)::get_distributed_spans();
                        sweep_tile_span(spans[I0], [&](auto idx0) {
                            index_t j = 0;
                            sweep_tile_span(spans[I1], [&](auto idx1) {
                                constexpr auto i_j_idx = make_tuple(idx0, idx1);
                                o_slice(i_j_idx)       = o_slice[i_j_idx] * weight[j] + bias[j];
                                ++j;
                            });
                        });
                    }
                    const auto rounded = cast_tile<QDataType>(o_slice);
                    auto q             = TileAsFloat(rounded);
                    tile_elementwise_inout([&](auto& e) { e *= start; }, q);
                    set_slice(s, q);
                    return rounded;
                };
                const auto c0 = round_slice(number<b * kBlockSlices>{});
                const auto c1 = round_slice(number<b * kBlockSlices + 1>{});
                set_q_block(b, c0, c1);
            });
        };
        if(NormArgOf(arena, team, &QrTdmGdpaRunArgs::layernorm_weight) != nullptr ||
           NormArgOf(arena, team, &QrTdmGdpaRunArgs::layernorm_bias) != nullptr)
            round_tile(bool_constant<true>{});
        else
            round_tile(bool_constant<false>{});
    }

    // The general copy's Q encodings (QrTdmGdpaQEncodings) wait in LDS, where a query tile reads
    // the encodings: no register holds the encodings over the trips. A team's slot: the kernels
    // without a head a team have the run-time arguments in registers and the team's park region
    // free; a head a team has a region for the encodings. Every wave writes its team's, the same
    // values.
    CK_TILE_DEVICE static char* QEncodingSlot(char* arena, index_t team)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        if constexpr(kHeadTeams)
        {
            static_assert(sizeof(QrTdmGdpaQEncodings) <= Layout::kEncodingBytes);
            return arena + Layout::kEncodingOffset + team * Layout::kEncodingBytes;
        }
        else
        {
            static_assert(sizeof(QrTdmGdpaQEncodings) <= Layout::kParkBytes);
            return arena + Layout::kParkOffset + team * Layout::kParkBytes;
        }
    }
    // The mask of pairs (QrTdmGdpaPairMask) waits behind the team's Q encodings, and is read
    // where a query tile's key tiles are taken and where a trip masks, a member at a time: no
    // register holds any of it over a trip.
    CK_TILE_DEVICE static uint32_t* PairMaskSlot(char* arena, index_t team)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        static_assert(sizeof(QrTdmGdpaPairMask) == 4 * sizeof(uint32_t) &&
                      sizeof(QrTdmGdpaQEncodings) % 8 == 0);
        if constexpr(kHeadTeams)
            static_assert(sizeof(QrTdmGdpaQEncodings) + sizeof(QrTdmGdpaPairMask) <=
                          Layout::kEncodingBytes);
        else
            static_assert(sizeof(QrTdmGdpaQEncodings) + sizeof(QrTdmGdpaPairMask) <=
                          Layout::kParkBytes);
        return reinterpret_cast<uint32_t*>(QEncodingSlot(arena, team) +
                                           sizeof(QrTdmGdpaQEncodings));
    }
    CK_TILE_DEVICE static void
    ParkPairMask(char* arena, index_t team, const QrTdmGdpaPairMask& pair_mask)
    {
#if defined(__gfx125__)
        auto* slot = to_lds(reinterpret_cast<QrTdmGdpaPairMask*>(PairMaskSlot(arena, team)));
        *slot      = pair_mask;
        s_wait_dscnt<0>();
#else
        ignore = arena;
        ignore = team;
        ignore = pair_mask;
#endif
    }
    // (the parked mask, the wave's one value of each member: its words read together)
    CK_TILE_DEVICE static QrTdmGdpaPairMask ParkedPairMask(char* arena, index_t team)
    {
        static_assert(offsetof(QrTdmGdpaPairMask, records) == 0 &&
                      offsetof(QrTdmGdpaPairMask, ktiles) == 8 &&
                      offsetof(QrTdmGdpaPairMask, context) == 12);
        QrTdmGdpaPairMask mask;
#if defined(__gfx125__)
        // (the slot's address computed here, each time: see MaskLanes)
        asm volatile("" : "+s"(team));
        const volatile auto* const slot = to_lds(PairMaskSlot(arena, team));
        const uint32_t words[4]         = {slot[0], slot[1], slot[2], slot[3]};
        mask.records                    = reinterpret_cast<const uint32_t*>(
            (static_cast<uint64_t>(amd_wave_read_first_lane(words[1])) << 32) |
            amd_wave_read_first_lane(words[0]));
        mask.ktiles  = static_cast<index_t>(amd_wave_read_first_lane(words[2]));
        mask.context = amd_wave_read_first_lane(words[3]);
#else
        ignore = arena;
        ignore = team;
#endif
        return mask;
    }
    // The query tiles, of the num_tiles > 0 from first_tile on (row0: the first one's first
    // row), that a mask of pairs masks no pair of over the nk key tiles, a bit a tile: the
    // bit mask's record of the tile keeps every pair of every key tile, and the context's
    // keys every row of the tile keeps reach the last key tile. A lane takes a tile, so the
    // wave's lanes have the first 32 tiles (a tile past the first 32 has no bit).
    CK_TILE_DEVICE static uint32_t PlainPairTiles([[maybe_unused]] const QrTdmGdpaPairMask& mask,
                                                  [[maybe_unused]] index_t first_tile,
                                                  [[maybe_unused]] index_t num_tiles,
                                                  [[maybe_unused]] index_t row0,
                                                  [[maybe_unused]] index_t nk)
    {
#if defined(__gfx125__)
        static_assert(get_warp_size() == 32);
        const index_t lane = get_lane_id();
        const index_t tile = min(lane, num_tiles - 1);
        bool plain         = lane < num_tiles;
        if(mask.records != nullptr)
        {
            const uint32_t tiles = cast_pointer_to_constant_address_space(
                mask.records)[(first_tile + tile) * (1 + kM0 * mask.ktiles)];
            plain = plain && ((tiles >> 30) & 1u) != 0 && (tiles & 0x7fffu) == 0 &&
                    static_cast<index_t>((tiles >> 15) & 0x7fffu) >= nk;
        }
        if(mask.context != QrTdmGdpaPairMask::kNoContext)
            plain = plain && ContextPlainTiles(mask.context, row0 + tile * kM0) >= nk;
        return __builtin_amdgcn_ballot_w32(plain);
#else
        return 0;
#endif
    }
    // (which tables there are, of the parked encodings: read where a query tile's Q is
    // encoded, no register holds it over the trips)
    CK_TILE_DEVICE static uint32_t ParkedQTables(char* arena, index_t team)
    {
#if defined(__gfx125__)
        asm volatile("" : "+s"(team));
        const volatile auto* const parked =
            to_lds(reinterpret_cast<QrTdmGdpaQEncodings*>(QEncodingSlot(arena, team)));
        return amd_wave_read_first_lane(static_cast<uint32_t>(parked->tables));
#else
        ignore = arena;
        ignore = team;
        return 0;
#endif
    }
    CK_TILE_DEVICE static void
    ParkQEncodings(char* arena, index_t team, const QrTdmGdpaQEncodings& encodings)
    {
#if defined(__gfx125__)
        auto* slot = to_lds(reinterpret_cast<QrTdmGdpaQEncodings*>(QEncodingSlot(arena, team)));
        *slot      = encodings;
        s_wait_dscnt<0>();
#else
        ignore = arena;
        ignore = team;
        ignore = encodings;
#endif
    }
    // The parked Q encodings on this wave's rows of a query tile's Q in LDS (region; row0: the
    // tile's first row of the batch's), ahead of the tile's Q read and layer norm: each lane
    // adds the kCount tables' rows to its columns of its rows, kNormLaneN columns at a time, in
    // fp32, and writes the rows back rounded once. A wave's rows and a lane's columns are the
    // QK gemm's. A run's Q and table rows are issued a run ahead of the run that is added.
    template <index_t kCount>
    CK_TILE_DEVICE static void
    EncodeQRowsOf(QDataType* region, index_t row0, char* arena, index_t team)
    {
#if defined(__gfx125__)
        using QkGemm = remove_cvref_t<decltype(Policy::template GetQKBlockGemm<Problem>())>;
        using QDstr =
            remove_cvref_t<decltype(Policy::template MakeQRegTileDistribution<Problem>())>;
        constexpr index_t kRun   = kNormLaneN;
        constexpr index_t kRuns  = kSubQKHeaddim / (2 * kRun);
        constexpr index_t kBands = QkGemm::MIterPerWarp;
        constexpr index_t kBand  = kM0 / kBands;
        static_assert(kSubQKHeaddim % (2 * kRun) == 0 && kM0 % kBands == 0);
        static_assert(kBands == 2, "a lane's two rows of a tile");
        static_assert(kCount >= 1 && kCount <= QrTdmGdpaQEncodings::kTables);
        // (kRun elements of Q's type, at an element's alignment)
        struct Run
        {
            QDataType e[kRun];
        };
        constexpr auto q_lds = Policy::template MakeQLdsBlockDescriptor<Problem>();
        const volatile auto* const parked =
            to_lds(reinterpret_cast<QrTdmGdpaQEncodings*>(QEncodingSlot(arena, team)));
        // this lane's first row and column of the tile
        const auto first       = QDstr{}.calculate_index();
        const index_t last_row = parked->last_row;
        const index_t row_0    = min(row0 + first[0], last_row);
        const index_t row_1    = min(row0 + first[0] + kBand, last_row);
        // the lane's rows of the tables: the rows' buckets (the loads issued one after another,
        // waited for together), then the rows' addresses at the lane's first column
        array<const QDataType*, kCount> table{};
        array<long_index_t, kCount> stride{};
        array<int32_t, kCount> bucket_0{};
        array<int32_t, kCount> bucket_1{};
        static_for<0, kCount, 1>{}([&](auto t) {
            table(t)                     = static_cast<const QDataType*>(parked->table[t]);
            stride(t)                    = parked->stride[t];
            const int32_t* const buckets = parked->bucket[t];
            bucket_0(t)                  = buckets[row_0];
            bucket_1(t)                  = buckets[row_1];
        });
        // (a run's reads and the sources: its Q in LDS, its row of each table)
        struct Reads
        {
            Run* q;
            Run from;
            Run add[kCount];
        };
        Run* q_at = nullptr;
        array<const QDataType*, kCount> add_at{};
        array<const QDataType*, kCount> rows_1{};
        static_for<0, kCount, 1>{}([&](auto t) {
            add_at(t) = table[t] + bucket_0[t] * stride[t] + first[1];
            rows_1(t) = table[t] + bucket_1[t] * stride[t] + first[1];
        });
        // (the first run of the lane's row `second`, then the run after the one read last)
        const auto to_row = [&](bool second) {
            q_at = reinterpret_cast<Run*>(region + q_lds.calculate_offset(make_tuple(
                                                       first[0] + (second ? kBand : 0), first[1])));
            if(second)
                static_for<0, kCount, 1>{}([&](auto t) { add_at(t) = rows_1[t]; });
        };
        const auto issue = [&](Reads& reads) {
            reads.q    = q_at;
            reads.from = *to_lds(q_at);
            static_for<0, kCount, 1>{}([&](auto t) {
                __builtin_memcpy(&reads.add[t], add_at[t], sizeof(Run));
                add_at(t) += 2 * kRun;
            });
            q_at += 2;
        };
        // (a row's runs are 2 * kRun elements apart in LDS: no pad within a row)
        static_assert(q_lds.calculate_offset(make_tuple(0, 2 * kRun)) -
                              q_lds.calculate_offset(make_tuple(0, 0)) ==
                          2 * kRun &&
                      q_lds.calculate_offset(make_tuple(0, kSubQKHeaddim - kRun)) -
                              q_lds.calculate_offset(make_tuple(0, 0)) ==
                          kSubQKHeaddim - kRun);
        Reads now;
        to_row(false);
        issue(now);
#pragma clang loop unroll(disable) vectorize(disable)
        for(index_t i = 0; i < kBands * kRuns; ++i)
        {
            Reads next = now;
            if(i + 1 < kBands * kRuns)
            {
                if(i + 1 == kRuns)
                    to_row(true);
                issue(next);
            }
            array<float, kRun> sum;
            for(index_t j = 0; j < kRun; ++j)
                sum(j) = type_convert<float>(now.from.e[j]);
            static_for<0, kCount, 1>{}([&](auto t) {
                for(index_t j = 0; j < kRun; ++j)
                    sum(j) += type_convert<float>(now.add[t].e[j]);
            });
            Run to;
            for(index_t j = 0; j < kRun; ++j)
                to.e[j] = type_convert<QDataType>(sum[j]);
            *to_lds(now.q) = to;
            now            = next;
        }
        // The next tile's buckets of the lane's rows, touched: read by then, the buckets are in the
        // cache (a tile's buckets are a few lines a table, and no line is read twice).
        // Nothing waits for these reads here.
        static_for<0, kCount, 1>{}([&](auto t) {
            const volatile int32_t* const buckets = parked->bucket[t];
            ignore                                = buckets[min(row_0 + kM0, last_row)];
            ignore                                = buckets[min(row_1 + kM0, last_row)];
        });
#else
        ignore = region;
        ignore = row0;
        ignore = arena;
        ignore = team;
#endif
    }
    // (... for the tables there are)
    CK_TILE_DEVICE static void
    EncodeQRows(QDataType* region, index_t row0, uint32_t tables, char* arena, index_t team)
    {
        static_for<1, QrTdmGdpaQEncodings::kTables + 1, 1>{}([&](auto count) {
            if(tables == static_cast<uint32_t>(count))
                EncodeQRowsOf<count>(region, row0, arena, team);
        });
    }

    // amd_tdm_load of built groups with a 64-bit instruction directly behind the tensor load
    // (PingPong::IssueTileTdm).
    CK_TILE_DEVICE static void IssueTdmGroups(const TDMGroups& load)
    {
        __builtin_amdgcn_sched_barrier(0);
        amd_tdm_load(load.g0, load.g1, load.g2);
        asm volatile("v_nop_e64" : : :);
        __builtin_amdgcn_sched_barrier(0);
    }

    // The workgroup's query tiles, one trip per (query tile, key tile) pair: a trip's head (a
    // barrier) waits for the transfers issued before the last head (its V and K, and the next
    // trip's K) and issues V two trips ahead and K three (three V and four K buffers, rotating),
    // then, kQIssueAhead trips before a query tile's last, the next Q: a head never waits for
    // the transfers it has just issued.
    //
    // The kernel has these loops twice (FmhaFwdKernel: kSelectableActivation): the default
    // call (FmhaFwdKernel::IsDefaultCall) runs the kDefaultCall copy, whose trips know none of
    // the run-time arguments; any other call runs the general copy, whose trips read the
    // arguments from LDS (ParkNormArgs).
    CK_TILE_HOST_DEVICE static bool DefaultCall(int32_t activation,
                                                float out_scale,
                                                int32_t window_size_left,
                                                int32_t window_size_right)
    {
        return TanhGelu(activation) && out_scale == 1.f && window_size_left < 0 &&
               window_size_right < 0;
    }
    // (kBatchRun: a workgroup on a run of batches, K and V resident, FmhaFwdBatchRunKernel.
    // keys_staged: the keys this batch takes are the ones the workgroup's last batch left
    // staged and scaled; later_batch: this batch is not the workgroup's first.)
    template <bool kDefaultCall,
              typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename StoreO,
              bool kBatchRun = false>
    CK_TILE_DEVICE void RunQTiles(bool_constant<kDefaultCall>,
                                  const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                  const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                  const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                  FmhaMask mask,
                                  index_t num_block_q_tiles,
                                  index_t seqlen_k,
                                  float scale_s,
                                  void* smem_arena,
                                  StoreO&& store_o,
                                  [[maybe_unused]] const QrTdmGdpaRunArgs& norm,
                                  [[maybe_unused]] const QrTdmGdpaQEncodings& encodings = {},
                                  [[maybe_unused]] const QrTdmGdpaPairMask& pair_mask   = {},
                                  bool_constant<kBatchRun>                              = {},
                                  [[maybe_unused]] bool keys_staged                     = false,
                                  bool later_batch = false) const
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;

        // Queued writes of the workgroup that had this LDS before must be in the LDS banks ahead
        // of the first transfer (see lds_flush): the flush goes out first, a dword a wave, and
        // passes under the set-up below.
        if(!later_batch)
            lds_flush_issue(static_cast<const uint32_t*>(smem_arena) +
                            amd_wave_read_first_lane(static_cast<index_t>(get_warp_id())));

        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();
        using Gemm0T          = remove_cvref_t<decltype(gemm_0)>;
        using Gemm1T          = remove_cvref_t<decltype(gemm_1)>;

        auto s_acc = gemm_0.MakeCBlockTile();
        auto o_acc = gemm_1.MakeCBlockTile();

        const TDMConfig tdm_config_q =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigQ<Problem>>();
        const TDMConfig tdm_config_k =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigK<Problem>>();
        const TDMConfig tdm_config_v =
            detail::make_qr_tdm_config<typename Policy::template LdsPaddingConfigV<Problem>>();

        char* const arena = static_cast<char*>(smem_arena);
        // this wave's team: its query tiles of the workgroup's and its Q / O region
        // (the workgroup's tiles split evenly, the first teams one more: a batch's last
        // workgroup keeps every team busy)
        const index_t team         = kResident ? get_warp_team_id() : 0;
        const index_t team_share   = kHeadTeams ? 0 : num_block_q_tiles / kTeams;
        const index_t team_extra   = kHeadTeams ? 0 : num_block_q_tiles - team_share * kTeams;
        const index_t first_q_tile = team * team_share + min(team, team_extra);
        const index_t num_q_tiles =
            kResident && !kHeadTeams ? team_share + (team < team_extra ? 1 : 0) : num_block_q_tiles;
        char* const q_region = [&]() {
            if constexpr(kResident)
                return arena + Layout::kTeamOffset + team * Layout::kTeamBytes;
            else
                return arena + Layout::kQOffset;
        }();

        auto q_dram_window = make_tile_window(
            q_dram_block_window_tmp, Policy::template MakeQDramTileDistribution<Problem>());
        if constexpr(kResident)
            move_tile_window(q_dram_window, {first_q_tile * kM0, 0});
        auto q_lds_view = make_tensor_view<address_space_enum::lds>(
            reinterpret_cast<QDataType*>(q_region),
            Policy::template MakeQLdsBlockDescriptor<Problem>());
        auto q_lds_store_window = make_tile_window(
            q_lds_view, Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto q_lds_read_window =
            make_tile_window(q_lds_view,
                             Policy::template MakeQLdsBlockDescriptor<Problem>().get_lengths(),
                             {0, 0},
                             Policy::template MakeQRegTileDistribution<Problem>());

        auto k_dram_window =
            make_tile_window(k_dram_block_window_tmp,
                             {0, 0},
                             Policy::template MakeKDramTileDistribution<Problem, true>());
        // the K buffers of this trip, the next two and a free one (the last trip's), rotated
        // at the end of a trip: no buffer arithmetic at a trip head. Resident: this trip's key
        // tile and the next trip's (k_buf2 and k_buf3 unused), walking the staged tiles.
        constexpr auto kBufOffsets = [] {
            if constexpr(kResident)
                return array<index_t, 7>{Layout::kKResOffset,
                                         Layout::kKResOffset,
                                         Layout::kKResOffset,
                                         Layout::kKResOffset,
                                         Layout::kVResOffset,
                                         Layout::kVResOffset,
                                         Layout::kVResOffset};
            else
                return array<index_t, 7>{Layout::kK0Offset,
                                         Layout::kK1Offset,
                                         Layout::kK2Offset,
                                         Layout::kK3Offset,
                                         Layout::kV0Offset,
                                         Layout::kV1Offset,
                                         Layout::kV2Offset};
        }();
        // a resident key tile's bytes, K and V
        constexpr auto kResStrides = [] {
            if constexpr(kResident)
                return array<index_t, 2>{Layout::kKStride, Layout::kVStride};
            else
                return array<index_t, 2>{0, 0};
        }();
        // (a head a team: the team's key tiles)
        char* const kv_arena = [&]() {
            if constexpr(kHeadTeams)
                return arena + team * Layout::kHeadStride;
            else
                return arena;
        }();
        KDataType* k_buf0 = reinterpret_cast<KDataType*>(kv_arena + kBufOffsets[0]);
        KDataType* k_buf1 = reinterpret_cast<KDataType*>(kv_arena + kBufOffsets[1]);
        KDataType* k_buf2 = reinterpret_cast<KDataType*>(kv_arena + kBufOffsets[2]);
        KDataType* k_buf3 = reinterpret_cast<KDataType*>(kv_arena + kBufOffsets[3]);
        auto k_lds_view   = make_tensor_view<address_space_enum::lds>(
            k_buf0, Policy::template MakeKLdsBlockDescriptor<Problem>());
        auto k_lds_write_window = make_tile_window(
            k_lds_view, Policy::template MakeKLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto k_lds_read_window =
            make_tile_window(k_lds_view,
                             make_tuple(number<kN0>{}, number<kK0>{}),
                             {0, 0},
                             Policy::template MakeKRegTileDistribution<Problem>());

        auto v_dram_window =
            make_tile_window(v_dram_block_window_tmp,
                             multi_index<2>{0, 0},
                             Policy::template MakeVDramTileDistribution<Problem>());
        // the V buffers of this trip, the next one and a free one, rotated as K's
        VDataType* v_buf0 = reinterpret_cast<VDataType*>(kv_arena + kBufOffsets[4]);
        VDataType* v_buf1 = reinterpret_cast<VDataType*>(kv_arena + kBufOffsets[5]);
        VDataType* v_buf2 = reinterpret_cast<VDataType*>(kv_arena + kBufOffsets[6]);
        auto v_lds_view   = make_tensor_view<address_space_enum::lds>(
            v_buf0, Policy::template MakeVLdsBlockDescriptor<Problem>());
        auto v_lds_write_window = make_tile_window(
            v_lds_view, Policy::template MakeVLdsBlockDescriptor<Problem>().get_lengths(), {0, 0});
        auto v_lds_read_window =
            make_tile_window(v_lds_view,
                             make_tuple(number<kK1>{}, number<kN1>{}),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        // (A head a team with its keys staged: a team has kKSlots slots, what the dispatch's
        // max_seqlen_k bounds. A batch with more keys than its caller said keeps to the slots, its
        // last key tiles left out, rather than staging over the slots' end.)
        const index_t nk = [&]() {
            const index_t tiles = integer_divide_ceil(seqlen_k, kN0);
            if constexpr(kHeadTeams && kKvStaged)
                return min(tiles, static_cast<index_t>(Layout::kKSlots));
            else
                return tiles;
        }();
        const auto q_origin        = q_dram_block_window_tmp.get_window_origin();
        const index_t q_issue_trip = nk > kQIssueAhead ? nk - kQIssueAhead : 0;
        constexpr index_t k0_loops = kQKHeaddim / kK0;
        constexpr index_t k1_loops = kN0 / kK1;
        char* const o_stage        = q_region;
        // the staged key tiles (resident)
        char* const k_res = kv_arena + kBufOffsets[0];
        char* const v_res = kv_arena + kBufOffsets[4];
        char* k_res_end   = k_res + nk * kResStrides[0];
        char* v_res_end   = v_res + nk * kResStrides[1];
        if constexpr(kResident)
            k_buf1 = reinterpret_cast<KDataType*>(nk > 1 ? k_res + kResStrides[0] : k_res);
        // A head a team whose key tiles rotate through its slots (kQKept): the key tiles stay
        // unscaled; the activation takes scale_s and O its factor.
        constexpr bool rotating = detail::qr_tdm_gdpa_q_kept<Policy>::value;
        // (the default call's copy, or the general one: RunQTiles)
        constexpr bool default_call = kDefaultCall;
        // (the copy that takes a mask of pairs: not a workgroup on a run of batches)
        constexpr bool pair_code = !default_call && !kBatchRun;
        // (The general copy's arguments in the form its loops take: a call with a mask of pairs
        // is marked in window_size_right, QrTdmGdpaPairMask::kWindowFlag added to the bound --
        // to the largest one where there is none --, so that a call without one reads its
        // windows and nothing more; the mask itself waits in LDS, ParkPairMask.)
        [[maybe_unused]] const QrTdmGdpaRunArgs run_args = [&]() {
            QrTdmGdpaRunArgs args = norm;
            if constexpr(pair_code)
            {
                if(pair_mask.records != nullptr ||
                   pair_mask.context != QrTdmGdpaPairMask::kNoContext)
                    args.window_size_right =
                        (args.window_size_right >= 0 ? args.window_size_right
                                                     : QrTdmGdpaPairMask::kWindowFlag - 1) +
                        QrTdmGdpaPairMask::kWindowFlag;
            }
            return args;
        }();
        if constexpr(kHeadTeams)
        {
            if constexpr(default_call)
                ParkNormArgs(arena, team, norm);
            else
                ParkNormArgs(arena, team, run_args);
        }
        if constexpr(!default_call)
        {
            ParkQEncodings(arena, team, encodings);
            if constexpr(pair_code)
                ParkPairMask(arena, team, pair_mask);
        }
        // (a window bound without the mark, and whether it has it)
        [[maybe_unused]] const auto window_bound = [](index_t right) -> index_t {
            return right >= QrTdmGdpaPairMask::kWindowFlag ? right - QrTdmGdpaPairMask::kWindowFlag
                                                           : right;
        };
        // (a query tile may take two ranges of key tiles, see k_ranges: not a head a team with
        // its few key tiles staged, which takes the tiles between as well)
        constexpr bool two_ranges = !default_call && !(kHeadTeams && !rotating);
        // The general copy's arguments at the place a trip reads, and the query tile of its
        // trips: parked in LDS for a head a team (NormArgOf, ParkTile); the other kernels
        // hold in registers what every trip takes (the activation, its scale) and the tile.
        [[maybe_unused]] index_t tile_now   = 0;
        [[maybe_unused]] const auto run_arg = [&](auto member) {
            if constexpr(kHeadTeams)
                return NormArgOf(arena, team, member);
            else
                return run_args.*member;
        };
        // (the windows, which a query tile's start and a masking trip take: a head a team
        // reads the windows from its parked arguments, the other kernels hold the windows)
        [[maybe_unused]] const auto window_arg = [&](int32_t QrTdmGdpaRunArgs::*member) -> index_t {
            if constexpr(kHeadTeams)
                return NormArgOf(arena, team, member);
            else
                return run_args.*member;
        };
        [[maybe_unused]] const auto set_tile = [&](index_t i_tile) {
            if constexpr(kHeadTeams)
                ParkTile(arena, team, i_tile);
            else
                tile_now = i_tile;
        };
        [[maybe_unused]] const auto tile_of_trip = [&]() -> index_t {
            if constexpr(kHeadTeams)
                return ParkedTile(arena, team);
            else
                return tile_now;
        };
        // The norms' scalars at a query tile's end: the default copy's are in registers (the
        // heads' count is a constant there); the general copy reads its own where needed,
        // as it reads the rest (NormArgOf), and keeps no register for the norm arguments over the
        // trips.
        const auto tile_norm = [&]() -> decltype(auto) {
            if constexpr(default_call)
                return (norm);
            else
            {
                QrTdmGdpaRunArgs n;
                n.inv_heads     = NormArgOf(arena, team, &QrTdmGdpaRunArgs::inv_heads);
                n.head_counts   = NormArgOf(arena, team, &QrTdmGdpaRunArgs::head_counts);
                n.clustered     = NormArgOf(arena, team, &QrTdmGdpaRunArgs::clustered);
                n.rms_norm_eps  = NormArgOf(arena, team, &QrTdmGdpaRunArgs::rms_norm_eps);
                n.layernorm_eps = NormArgOf(arena, team, &QrTdmGdpaRunArgs::layernorm_eps);
                return n;
            }
        };
        constexpr bool prescaled = kPrescaleKV && !rotating;
        // what O takes of the activation past a tile's trips instead of every score (0: nothing)
        // (the default copy: as it always was, known when it is compiled)
        // (the default copy's activation is the one it is compiled for)
        constexpr int32_t kDefaultActivationId =
            static_cast<int32_t>(AttentionActivationId::FAST_GELU);
        static_assert(Base::Activation == BlockAttentionActivationEnum::FAST_GELU);
        const float act_o_factor = [&]() {
            if constexpr(!kActFactorOnO || prescaled)
                return 0.f;
            else if constexpr(default_call)
                return attention_activation_lead(kDefaultActivationId) * scale_s;
            else
                return attention_activation_lead(norm.activation) * scale_s * norm.out_scale;
        }();
        constexpr bool act_on_o = kActFactorOnO && !prescaled;
        // query tile i_q of this team, of the workgroup's
        const auto store_o_tile = [&](const auto& o_tile, index_t i_q) {
            store_o(o_tile, i_q + first_q_tile, static_cast<void*>(o_stage));
        };

        // no keys (a batch's empty key set): O is 0 (a head a team: its norms of that, below)
        if(!kHeadTeams && nk == 0)
        {
            clear_tile(o_acc);
            for(index_t i_q = 0; i_q < num_q_tiles; ++i_q)
            {
                store_o_tile(o_acc, i_q);
                s_wait_asynccnt<0>(); // the next tile stages in the same region
            }
            return;
        }

        // plain_tiles: [first, end) of this team's query tiles whose every key tile is plain
        // (within the windows of every row, no pair masked: PlainPairTiles), every tile when
        // the call has no window and no mask of pairs. Such a query tile takes every key tile
        // and reads no parked argument and no record. Bit kNoQTables: the call has no Q
        // encoding table. A workgroup on a run of batches tests its windows at every tile.
        static constexpr uint32_t kPlainTileBits = 15;
        static constexpr uint32_t kPlainTileMax  = (1u << kPlainTileBits) - 1;
        static constexpr uint32_t kNoQTables     = 1u << (2 * kPlainTileBits);
        [[maybe_unused]] index_t plain_lo        = 0;
        [[maybe_unused]] uint32_t plain_len      = 0;
        [[maybe_unused]] uint32_t plain_tiles    = 0;
        if constexpr(!default_call && !kBatchRun)
        {
            const index_t left  = run_args.window_size_left;
            const index_t right = window_bound(run_args.window_size_right);
            // (tile_plain's bounds, solved for the tile: a tile's first row is row + its
            // index * kM0)
            const index_t row        = q_origin.at(I0) + first_q_tile * kM0 + run_args.window_shift;
            const index_t past_right = nk * kN0 - right - 1 - row;
            const index_t in_left    = min(left, index_t{QrTdmGdpaPairMask::kWindowFlag}) + 1 - row;
            index_t first = right < 0 || past_right <= 0 ? 0 : (past_right + kM0 - 1) / kM0;
            index_t end   = left < 0 ? kPlainTileMax : in_left <= 0 ? 0 : in_left / kM0;
            if(run_args.window_size_right >= QrTdmGdpaPairMask::kWindowFlag)
            {
                uint32_t tiles = 0;
                if(first < 32 && num_q_tiles > 0)
                    tiles = PlainPairTiles(pair_mask,
                                           first_q_tile,
                                           num_q_tiles,
                                           q_origin.at(I0) + first_q_tile * kM0,
                                           nk) &
                            (~0u << first);
                if(tiles == 0)
                    first = end = 0;
                else
                {
                    // (the first run of set bits)
                    first               = __builtin_ctz(tiles);
                    const uint32_t past = ~(tiles >> first);
                    end = min(end, first + (past != 0 ? index_t{__builtin_ctz(past)} : 32));
                }
            }
            plain_tiles =
                static_cast<uint32_t>(min(first, index_t{kPlainTileMax})) |
                (static_cast<uint32_t>(min(end, index_t{kPlainTileMax})) << kPlainTileBits);
            if(encodings.tables == 0)
                plain_tiles |= kNoQTables;
        }
        [[maybe_unused]] const auto every_tile_plain = [&](index_t i_tile) {
            const uint32_t tile = static_cast<uint32_t>(i_tile);
            return tile >= (plain_tiles & kPlainTileMax) &&
                   tile < ((plain_tiles >> kPlainTileBits) & kPlainTileMax);
        };
        // The key tiles a query tile takes, [lo, hi) and then [lo2, hi2) (none: lo2 == hi2;
        // else past hi): every one, or under the general copy's masks the tiles any of its rows
        // keeps a key of. The windows and the bit mask's record give one range; a context gives
        // its keys' tiles and, for target rows that keep the key at the row's own position, a
        // second range when the context's tiles do not reach that far. At least one tile, so
        // that a query tile that keeps no key still runs a trip (its scores all masked).
        struct KRanges
        {
            index_t lo;
            index_t hi;
            index_t lo2;
            index_t hi2;
        };
        // (... and the range the loops hold over a query tile's trips: the first one, then
        // the second. While a second one is to come lo is hi + 1: no trip of the first range
        // is then the one that issues the next Q, q_issue_of, and its end is not the tile's.)
        struct KRange
        {
            index_t lo;
            index_t hi;
        };
        const auto k_ranges = [&]([[maybe_unused]] index_t i_q) -> KRanges {
            if constexpr(default_call)
                return {0, nk, 0, 0};
            else
            {
                if(every_tile_plain(i_q) || nk <= 0)
                    return {0, nk, 0, 0};
                const index_t left  = window_arg(&QrTdmGdpaRunArgs::window_size_left);
                const index_t bound = window_arg(&QrTdmGdpaRunArgs::window_size_right);
                if(left < 0 && bound < 0)
                    return {0, nk, 0, 0};
                const index_t right = window_bound(bound);
                // (the tile's rows take the keys from its first row's first to its last row's
                // last)
                const index_t row0 = q_origin.at(I0) + (first_q_tile + i_q) * kM0;
                const index_t row  = row0 + window_arg(&QrTdmGdpaRunArgs::window_shift);
                index_t lo         = 0;
                index_t hi         = nk;
                if(left >= 0)
                    lo = row > left ? (row - left) / kN0 : 0;
                if(right >= 0)
                    hi = row + kM0 - 1 + right >= 0 ? (row + kM0 - 1 + right) / kN0 + 1 : 0;
                hi          = min(hi, nk);
                index_t lo2 = 0;
                index_t hi2 = 0;
                if(pair_code && bound >= QrTdmGdpaPairMask::kWindowFlag)
                {
                    // (... restricted to the key tiles the bit mask's record of the tile names)
                    const QrTdmGdpaPairMask parked = ParkedPairMask(arena, team);
                    const uint32_t* const records  = parked.records;
                    if(records != nullptr)
                    {
                        const index_t ktiles = parked.ktiles;
                        const uint32_t tiles = cast_pointer_to_constant_address_space(
                            records)[(first_q_tile + i_q) * (1 + kM0 * ktiles)];
                        lo = max(lo, static_cast<index_t>(tiles & 0x7fffu));
                        hi = min(hi, static_cast<index_t>((tiles >> 15) & 0x7fffu));
                    }
                    const uint32_t ctx = parked.context;
                    if(ctx != QrTdmGdpaPairMask::kNoContext)
                    {
                        const index_t c = static_cast<index_t>(ctx & QrTdmGdpaPairMask::kNoContext);
                        // (the targets' own keys, of the tiles so far)
                        if((ctx & QrTdmGdpaPairMask::kTargetSelf) != 0 && row0 + kM0 > c)
                        {
                            lo2 = max(max(row0, c) / kN0, lo);
                            hi2 = min((row0 + kM0 - 1) / kN0 + 1, hi);
                        }
                        // (the context's keys: under kContextCausal a tile within the context
                        // takes the keys up to its last row's)
                        const index_t keys =
                            (ctx & QrTdmGdpaPairMask::kContextCausal) != 0 && row0 + kM0 <= c
                                ? row0 + kM0
                                : c;
                        hi = min(hi, (keys + kN0 - 1) / kN0);
                        if(lo2 >= hi2)
                            lo2 = hi2 = 0;
                        else if(hi <= lo)
                        {
                            // (no context key: the targets' own alone)
                            lo  = lo2;
                            hi  = hi2;
                            lo2 = hi2 = 0;
                        }
                        else if(!two_ranges || lo2 <= hi)
                        {
                            // (one range)
                            hi  = max(hi, hi2);
                            lo2 = hi2 = 0;
                        }
                    }
                }
                lo = min(lo, nk - 1);
                hi = max(hi, lo + 1);
                return {lo, hi, lo2, hi2};
            }
        };
        // (a query tile's first range as the loops hold it, and its first key tile)
        const auto first_range = [&](const KRanges& r) -> KRange {
            if constexpr(two_ranges)
                return {r.hi2 > r.lo2 ? r.hi + 1 : r.lo, r.hi};
            else
                return {r.lo, r.hi};
        };
        [[maybe_unused]] const auto k_range = [&](index_t i_q) -> KRange {
            const KRanges r = k_ranges(i_q);
            return {r.lo, r.hi};
        };
        // The general copy's masks in a trip. A query tile's plain key tiles, [plain_lo,
        // plain_lo + plain_len): the key tiles no window and no mask of pairs touches a score of --
        // within the windows of every row of the tile, among the key tiles the bit mask's
        // record keeps every pair of, ahead of the first one a context masks a pair of. The two
        // bounds are taken once a tile (tile_plain), and a trip tests its key tile against the
        // range and nothing else: these two scalars are all of the masks a trip holds over its QK
        // gemm. A key tile out of the range reads what it masks past the gemm (the trip).
        [[maybe_unused]] const auto tile_plain = [&](index_t i_tile) {
            if(every_tile_plain(i_tile))
            {
                plain_lo  = 0;
                plain_len = static_cast<uint32_t>(max(nk, index_t{0}));
                return;
            }
            // (floor(x / kN0))
            const auto tiles_below = [](index_t x) -> index_t {
                return x >= 0 ? x / kN0 : -((kN0 - 1 - x) / kN0);
            };
            index_t lo          = 0;
            index_t hi          = nk;
            const index_t left  = window_arg(&QrTdmGdpaRunArgs::window_size_left);
            const index_t bound = window_arg(&QrTdmGdpaRunArgs::window_size_right);
            if(left >= 0 || bound >= 0)
            {
                const index_t right = window_bound(bound);
                const index_t row0  = q_origin.at(I0) + (first_q_tile + i_tile) * kM0;
                const index_t row   = row0 + window_arg(&QrTdmGdpaRunArgs::window_shift);
                // (key - query of a key tile's scores: from its first key and the tile's last
                // row to its last key and the tile's first row)
                if(left >= 0)
                    lo = max(lo, tiles_below(row + kM0 - 1 - left + kN0 - 1));
                if(right >= 0)
                    hi = min(hi, tiles_below(row + right + 1));
                if(pair_code && bound >= QrTdmGdpaPairMask::kWindowFlag)
                {
                    const QrTdmGdpaPairMask parked = ParkedPairMask(arena, team);
                    const uint32_t* const records  = parked.records;
                    if(records != nullptr)
                    {
                        const uint32_t tiles = cast_pointer_to_constant_address_space(
                            records)[(first_q_tile + i_tile) * (1 + kM0 * parked.ktiles)];
                        if((tiles >> 30) & 1u)
                        {
                            lo = max(lo, static_cast<index_t>(tiles & 0x7fffu));
                            hi = min(hi, static_cast<index_t>((tiles >> 15) & 0x7fffu));
                        }
                        else
                            hi = lo;
                    }
                    const uint32_t ctx = parked.context;
                    if(ctx != QrTdmGdpaPairMask::kNoContext)
                        hi = min(hi, ContextPlainTiles(ctx, row0));
                }
            }
            plain_lo  = lo;
            plain_len = hi > lo ? static_cast<uint32_t>(hi - lo) : 0u;
        };
        // (the trip of a query tile that issues the next tile's Q)
        const auto q_issue_of = [&]([[maybe_unused]] const KRange& r) {
            if constexpr(default_call)
                return q_issue_trip;
            else
                return r.hi - r.lo > kQIssueAhead ? r.hi - kQIssueAhead : r.lo;
        };
        // (the default copy's trips; the general copy's loop ends with its last query tile, and
        // holds no count of trips over the query tiles)
        [[maybe_unused]] const index_t num_total = nk * num_q_tiles;
        // (the key tiles rotate in the order of the trips: a query tile's, then the next one's)
        constexpr bool ranged_issue = !default_call && (!kResident || rotating);
        // K / V of the next key tile into a buffer: the key tiles in order, round and round (the
        // windows walk the key tiles and go back to the first after the last). Past the last trip
        // the issues go on into free buffers, unread, rather than a branch at every trip head for
        // these few tiles. Each is one TDM instruction per wave (a window has one coordinate).
        index_t k_tile_next = 0;
        index_t v_tile_next = 0;
        // (ranged_issue: the query tile whose key tiles are being issued, and the end of the key
        // tiles)
        [[maybe_unused]] index_t k_issue_q  = 0;
        [[maybe_unused]] index_t k_issue_hi = nk;
        // (... and the tiles K's last issue went on: V's tile is issued after K's, see issue_v)
        [[maybe_unused]] index_t k_step = 1;
        if constexpr(ranged_issue)
        {
            const KRanges r = k_ranges(0);
            k_tile_next     = r.lo;
            k_issue_hi      = r.hi;
            move_tile_window(k_dram_window, {r.lo * kN0, 0});
            move_tile_window(v_dram_window, multi_index<2>{r.lo * kN0, 0});
        }
        // (the tiles from the one issued to the next: 1, or to the first of the next query
        // tile's, the first query tile's after the last)
        [[maybe_unused]] const auto issue_step =
            [&](index_t& tile_next, index_t& issue_q, index_t& issue_hi) {
                index_t step = 1;
                if(__builtin_expect(++tile_next == issue_hi, 0))
                {
                    // (the query tile's second range after its first: its end is another)
                    KRanges r = k_ranges(issue_q);
                    if(two_ranges && r.hi2 > r.lo2 && issue_hi == r.hi)
                    {
                        step      = r.lo2 - (tile_next - 1);
                        tile_next = r.lo2;
                        issue_hi  = r.hi2;
                    }
                    else
                    {
                        issue_q   = issue_q + 1 < num_q_tiles ? issue_q + 1 : 0;
                        r         = k_ranges(issue_q);
                        step      = r.lo - (tile_next - 1);
                        tile_next = r.lo;
                        issue_hi  = r.hi;
                    }
                }
                return step;
            };
        // A trip's key tile of K, and of V: the load's descriptor straight from the windows'
        // wave-uniform scalars (make_tdm_groups), so that each of its words is a scalar
        // register's where the load is issued.
        const auto issue_k = [&](KDataType* buf) {
            k_lds_write_window.set_bottom_tensor_view_data_ptr(buf);
            const TDMGroups k_load =
                k_dram_window.make_tdm_groups(tdm_config_k, k_lds_write_window);
            IssueTdmGroups(k_load);
            if constexpr(ranged_issue)
            {
                k_step = issue_step(k_tile_next, k_issue_q, k_issue_hi);
                move_tile_window(k_dram_window, {k_step * kN0, 0});
            }
            else
            {
                const bool wrap = ++k_tile_next == nk;
                move_tile_window(k_dram_window, {wrap ? -(nk - 1) * kN0 : kN0, 0});
                k_tile_next = wrap ? 0 : k_tile_next;
            }
        };
        const auto issue_v = [&](VDataType* buf) {
            v_lds_write_window.set_bottom_tensor_view_data_ptr(buf);
            const TDMGroups v_load =
                v_dram_window.make_tdm_groups(tdm_config_v, v_lds_write_window);
            IssueTdmGroups(v_load);
            // (ranged_issue: a key tile's V is issued after its K and ahead of the next tile's
            // K, and goes on as K did: no cursor of its own held over the trips)
            if constexpr(ranged_issue)
                move_tile_window(v_dram_window, multi_index<2>{k_step * kN0, 0});
            else
            {
                const bool wrap = ++v_tile_next == nk;
                move_tile_window(v_dram_window, multi_index<2>{wrap ? -(nk - 1) * kN0 : kN0, 0});
                v_tile_next = wrap ? 0 : v_tile_next;
            }
        };
        // a trip's first kK0 slice of K, read ahead of its QK
        using KTile           = decltype(load_tile(k_lds_read_window));
        auto k_tiles          = generate_tuple([](auto) { return KTile{}; }, number<k0_loops>{});
        const auto prefetch_k = [&](KDataType* buf) {
            k_lds_read_window.set_bottom_tensor_view_data_ptr(buf);
            k_tiles(I0) = load_tile(k_lds_read_window);
            if constexpr(k0_loops > 1)
                move_tile_window(k_lds_read_window, {0, kK0});
        };

        // The next query tile's Q. Resident: each wave the rows it reads (the QK gemm's: its
        // rows of each M iteration, one box an iteration), so a wave waits for its own
        // transfers only and its team needs no barrier.
        using QkGemm              = remove_cvref_t<decltype(gemm_0)>;
        constexpr index_t kQBands = QkGemm::MIterPerWarp;
        constexpr index_t kQBand  = kM0 / kQBands; // an M iteration's rows
        constexpr index_t kWaves  = Problem::kBlockSize / get_warp_size();
        auto q_band_window        = make_tile_window(
            q_dram_window.get_bottom_tensor_view(),
            make_tuple(number<kQBand>{}, number<kSubQKHeaddim>{}),
            q_dram_window.get_window_origin(),
            make_static_tile_distribution(
                tile_distribution_encoding<
                           sequence<>,
                           tuple<sequence<kWaves, kQBand / kWaves>, sequence<kSubQKHeaddim>>,
                           tuple<sequence<1>>,
                           tuple<sequence<0>>,
                           sequence<1, 2>,
                           sequence<1, 0>>{},
                bool_constant<true>{}));
        // (region: the Q region the tile lands in, where a team has two: Q kept)
        const auto issue_q = [&]([[maybe_unused]] QDataType* region = nullptr) {
            if constexpr(kResident)
            {
                static_for<0, kQBands, 1>{}([&](auto m) {
                    auto q_band_lds =
                        make_tile_window(q_lds_view,
                                         make_tuple(number<kQBand>{}, number<kSubQKHeaddim>{}),
                                         {m * kQBand, 0});
                    if(region != nullptr)
                        q_band_lds.set_bottom_tensor_view_data_ptr(region);
                    PingPong::IssueTileTdm(tdm_config_q, q_band_lds, q_band_window);
                    move_tile_window(q_band_window, {kQBand, 0});
                });
            }
            else
            {
                PingPong::IssueTileTdm(tdm_config_q, q_lds_store_window, q_dram_window);
                move_tile_window(q_dram_window, {kM0, 0});
            }
        };

        // A trip: S = Q K_i^T, P = act(S), O += P V_i, the next trip's first K slice read under
        // the PV gemm. Resident: then on to the next staged key tile, the first after the last.
        auto q_tile = decltype(load_tile(q_lds_read_window)){};
        index_t i_k = 0; // key tile of this trip
        // (the general copy: the Q encodings on this wave's rows of query tile i_tile of this
        // team, in its region of LDS, ahead of the tile's Q read. Which tables there are is
        // read of the parked encodings, once a tile; a call plain_tiles says has none reads
        // nothing.)
        [[maybe_unused]] const auto encode_q = [&]([[maybe_unused]] QDataType* region,
                                                   [[maybe_unused]] index_t i_tile) {
            if constexpr(!default_call)
            {
                const uint32_t tables =
                    (plain_tiles & kNoQTables) != 0 ? 0u : ParkedQTables(arena, team);
                if(tables != 0)
                    EncodeQRows(region,
                                q_origin.at(I0) + (first_q_tile + i_tile) * kM0,
                                tables,
                                arena,
                                team);
            }
        };

        // (prefetch: the trip reads the next trip's first K slice under its PV gemm. A head a
        // team keeps no K slice across a tile's end, where the registers are short: it reads
        // a tile's first one before the tile's trips.)
        const auto trip = [&](bool prefetch = true) {
            // S = Q K^T: the first slice already in registers
            clear_tile(s_acc);
            static_for<0, k0_loops, 1>{}([&](auto i_k0) {
                // (a slice's read is written a slice ahead of its gemm, so that the reads stay
                // ahead of the WMMAs where the scheduling groups below are not applied)
                if constexpr(i_k0 == 0 && k0_loops > 1)
                    k_tiles(number<1>{}) = load_tile(k_lds_read_window);
                if constexpr(i_k0 + 2 < k0_loops)
                {
                    move_tile_window(k_lds_read_window, {0, kK0});
                    k_tiles(number<i_k0 + 2>{}) = load_tile(k_lds_read_window);
                }
                gemm_0(s_acc,
                       get_slice_tile(
                           q_tile, sequence<0, i_k0 * kK0>{}, sequence<kM0, (i_k0 + 1) * kK0>{}),
                       k_tiles[i_k0]);
            });
            PingPong::template SchedReadsAheadOfWmma<Gemm0T::MIterPerWarp,
                                                     Gemm0T::MIterPerWarp * Gemm0T::NIterPerWarp *
                                                         k0_loops,
                                                     kQkReadAheadWmma,
                                                     2>();
            move_tile_window(k_lds_read_window, {0, -kK0 * (k0_loops - 1)});

            const index_t k_start = i_k * kN0;
            // (the keys past the end: the masked score)
            const auto mask_keys_end = [&]() {
                if(mask.IsEdgeTile(q_origin.at(I0), k_start, number<kM0>{}, number<kN0>{}))
                {
                    set_tile_if(
                        s_acc, type_convert<SaccDataType>(Base::kMaskedScore), [&](auto tile_idx) {
                            return mask.IsOutOfBound(q_origin.at(I0) + tile_idx.at(I0),
                                                     k_start + tile_idx.at(I1));
                        });
                }
            };

            // P = act(scale_s S), without its constant factor where O takes it
            auto p_compute =
                make_static_distributed_tensor<SMPLComputeDataType>(s_acc.get_tile_distribution());
            mask_keys_end();
            // The general copy, a key tile out of the query tile's plain ones (tile_plain): its
            // masks, with the mask arguments read here.
            if constexpr(!default_call)
            {
                if(static_cast<uint32_t>(i_k - plain_lo) >= plain_len)
                {
                    // A window of keys a query (as qr_tdm_pingpong takes a mask's tiles): an edge
                    // tile of the windows has the keys out of a query's window at the masked
                    // score (MaskWindow).
                    const index_t left  = window_arg(&QrTdmGdpaRunArgs::window_size_left);
                    const index_t bound = window_arg(&QrTdmGdpaRunArgs::window_size_right);
                    if(left >= 0 || bound >= 0)
                    {
                        const index_t tile  = tile_of_trip();
                        const index_t right = window_bound(bound);
                        const index_t row0  = q_origin.at(I0) + (first_q_tile + tile) * kM0;
                        const index_t window_row =
                            row0 + window_arg(&QrTdmGdpaRunArgs::window_shift);
                        const index_t window_lo = left >= 0 ? -left : -0x40000000;
                        const index_t window_hi = right >= 0 ? right : 0x40000000;
                        // (key - query over the tile: from d_min at its last row and first key
                        // to d_max at its first row and last key)
                        const index_t d_min = k_start - (window_row + kM0 - 1);
                        const index_t d_max = k_start + kN0 - 1 - window_row;
                        if(d_min < window_lo || d_max > window_hi)
                            MaskWindow(s_acc,
                                       window_lo - (k_start - window_row),
                                       window_hi - (k_start - window_row));
                        // ... and a call with a mask of pairs (QrTdmGdpaPairMask, parked):
                        if(pair_code && bound >= QrTdmGdpaPairMask::kWindowFlag)
                        {
                            // the pairs the bit mask leaves out: the tile's record, unless every
                            // pair of its key tiles is kept (a key tile the record does not name
                            // is one a window brought: its pairs are tested too)
                            const QrTdmGdpaPairMask parked = ParkedPairMask(arena, team);
                            const uint32_t* const records  = parked.records;
                            if(records != nullptr)
                            {
                                const index_t ktiles = parked.ktiles;
                                const uint32_t* const record =
                                    records + (first_q_tile + tile) * (1 + kM0 * ktiles);
                                const uint32_t bits =
                                    cast_pointer_to_constant_address_space(record)[0];
                                const index_t lo = static_cast<index_t>(bits & 0x7fffu);
                                const index_t hi = static_cast<index_t>((bits >> 15) & 0x7fffu);
                                if(!((bits >> 30) & 1u) || i_k < lo || i_k >= hi)
                                    MaskBits(s_acc, record + 1 + i_k * 16, ktiles * 16);
                            }
                            // ... and the pairs a context leaves out, from the first key tile that
                            // is not of the context's keys every row of the tile keeps
                            const uint32_t ctx = parked.context;
                            if(ctx != QrTdmGdpaPairMask::kNoContext &&
                               i_k >= ContextPlainTiles(ctx, row0))
                                MaskContext(s_acc, row0, k_start, ctx);
                        }
                    }
                }
            }
            // The activation's constants (attention_activation) are on the staged K
            // and V (prescale_tiles), or the scale on the score and the rest on O past the
            // tile's trips, or all of it on P. The default copy's activation is a constant.
            {
                const int32_t id = [&]() {
                    if constexpr(default_call)
                        return kDefaultActivationId;
                    else
                        return run_arg(&QrTdmGdpaRunArgs::activation);
                }();
                if constexpr(prescaled)
                    attention_activation(s_acc.get_thread_buffer(),
                                         p_compute.get_thread_buffer(),
                                         id,
                                         1.f,
                                         1.f,
                                         true,
                                         false);
                else if constexpr(kActFactorOnO)
                    attention_activation(s_acc.get_thread_buffer(),
                                         p_compute.get_thread_buffer(),
                                         id,
                                         scale_s,
                                         1.f,
                                         false,
                                         false);
                else
                {
                    const float out_scale = [&]() {
                        if constexpr(default_call)
                            return 1.f;
                        else
                            return run_arg(&QrTdmGdpaRunArgs::out_scale);
                    }();
                    attention_activation(s_acc.get_thread_buffer(),
                                         p_compute.get_thread_buffer(),
                                         id,
                                         scale_s,
                                         attention_activation_lead(id) * scale_s * out_scale,
                                         false,
                                         true);
                }
            }
            auto p_tile = Base::template RepackPForGemm1<remove_cvref_t<decltype(gemm_1)>>(
                cast_tile<typename Base::PDataType>(p_compute));

            // the next trip's first K slice, under this trip's PV gemm (past the last trip:
            // a landed tile, unused)
            if(prefetch)
                prefetch_k(k_buf1);

            // O += P V_i
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_buf0);
            auto v_tile = load_tile_transpose(v_lds_read_window);
            static_for<0, k1_loops, 1>{}([&](auto i_k1) {
                auto p_slice = get_slice_tile(
                    p_tile, sequence<0, i_k1 * kK1>{}, sequence<kM0, (i_k1 + 1) * kK1>{});
                if constexpr(i_k1 + 1 < k1_loops)
                {
                    gemm_1(o_acc, p_slice, v_tile);
                    move_tile_window(v_lds_read_window, multi_index<2>{kK1, 0});
                    v_tile = load_tile_transpose(v_lds_read_window);
                }
                else
                    gemm_1(o_acc, p_slice, v_tile);
            });
            move_tile_window(v_lds_read_window, multi_index<2>{-kK1 * (k1_loops - 1), 0});
            PingPong::template SchedReadsAheadOfWmma<Gemm1T::MIterPerWarp,
                                                     Gemm1T::MIterPerWarp * Gemm1T::NIterPerWarp *
                                                         k1_loops,
                                                     kPvReadAheadWmma,
                                                     2>();
            if constexpr(kResident)
            {
                // (rotating: the caller rotates its buffers)
                if constexpr(!rotating)
                {
                    k_buf0              = k_buf1;
                    char* const k_after = reinterpret_cast<char*>(k_buf1) + kResStrides[0];
                    k_buf1 = reinterpret_cast<KDataType*>(k_after == k_res_end ? k_res : k_after);
                    char* const v_after = reinterpret_cast<char*>(v_buf0) + kResStrides[1];
                    v_buf0 = reinterpret_cast<VDataType*>(v_after == v_res_end ? v_res : v_after);
                }
            }
        };

        // Resident: the first team stages `tiles` key tiles (the next ones of the batch, round
        // and round) and, once the tiles landed and every wave is past a barrier, scales the tiles
        // in place (its waves a tile's rows, the lanes a row's columns: kPrescaleKV). A head a
        // team: each team its head's.
        const auto stage_tiles = [&](index_t tiles) {
            if(kHeadTeams || team == 0)
            {
                for(index_t t = 0; t < tiles; ++t)
                {
                    issue_k(reinterpret_cast<KDataType*>(k_res + t * kResStrides[0]));
                    issue_v(reinterpret_cast<VDataType*>(v_res + t * kResStrides[1]));
                }
            }
        };
        const auto prescale_tiles = [&](index_t tiles) {
            if constexpr(kPrescaleKV)
            {
                if(kHeadTeams || team == 0)
                {
                    const auto scale_tiles = [&](auto& lds_view,
                                                 char* base,
                                                 index_t stride,
                                                 float factor,
                                                 auto cols) {
                        constexpr index_t kCols  = decltype(cols)::value;
                        constexpr index_t kLanes = get_warp_size();
                        static_assert(kN0 % kWaves == 0 && kCols % kLanes == 0);
                        auto window = make_tile_window(
                            lds_view,
                            make_tuple(number<kN0>{}, number<kCols>{}),
                            {0, 0},
                            make_static_tile_distribution(
                                tile_distribution_encoding<sequence<>,
                                                           tuple<sequence<kWaves, kN0 / kWaves>,
                                                                 sequence<kLanes, kCols / kLanes>>,
                                                           tuple<sequence<1>, sequence<2>>,
                                                           tuple<sequence<0>, sequence<0>>,
                                                           sequence<1, 2>,
                                                           sequence<1, 1>>{}));
                        using DataType = remove_cvref_t<typename decltype(window)::DataType>;
                        for(index_t t = 0; t < tiles; ++t)
                        {
                            window.set_bottom_tensor_view_data_ptr(
                                reinterpret_cast<DataType*>(base + t * stride));
                            auto rows = cast_tile<float>(load_tile(window));
                            tile_elementwise_inout([&](auto& x) { x *= factor; }, rows);
                            store_tile(window, cast_tile<DataType>(rows));
                        }
                    };
                    // (the default copy: the tanh GELU's constants; the general one: its
                    // head's activation's, and the scale past it)
                    const float k_factor = [&]() {
                        if constexpr(default_call)
                            return attention_activation_in(kDefaultActivationId) * scale_s;
                        else
                            return attention_activation_in(norm.activation) * scale_s;
                    }();
                    const float v_factor = [&]() {
                        if constexpr(default_call)
                            return attention_activation_out(kDefaultActivationId);
                        else
                            return attention_activation_out(norm.activation) * norm.out_scale;
                    }();
                    // (the general copy: a factor of 1 is no pass, as RELU's are at a scale of 1)
                    if(default_call || k_factor != 1.f)
                        scale_tiles(
                            k_lds_view, k_res, kResStrides[0], k_factor, number<kSubQKHeaddim>{});
                    if(default_call || v_factor != 1.f)
                        scale_tiles(v_lds_view, v_res, kResStrides[1], v_factor, number<kN1>{});
                }
            }
            else
                ignore = tiles;
        };
        // (the general copy: the walk goes on from staged tile t, the first of a query tile's)
        [[maybe_unused]] const auto seek_tile = [&](index_t t) {
            char* const k_at    = k_res + t * kResStrides[0];
            char* const k_after = k_at + kResStrides[0];
            k_buf0              = reinterpret_cast<KDataType*>(k_at);
            k_buf1 = reinterpret_cast<KDataType*>(k_after == k_res_end ? k_res : k_after);
            v_buf0 = reinterpret_cast<VDataType*>(v_res + t * kResStrides[1]);
        };
        // the staged tiles the trips walk
        const auto walk_tiles = [&](index_t tiles) {
            k_res_end = k_res + tiles * kResStrides[0];
            v_res_end = v_res + tiles * kResStrides[1];
            k_buf0    = reinterpret_cast<KDataType*>(k_res);
            k_buf1    = reinterpret_cast<KDataType*>(tiles > 1 ? k_res + kResStrides[0] : k_res);
            v_buf0    = reinterpret_cast<VDataType*>(v_res);
        };

        // A head a team, the general copy: a team past the workgroup's heads (fewer heads than
        // teams, or a cluster's last workgroup) transfers and computes nothing. It keeps the
        // other teams' barriers, in the same order: the prologue's, a rotating trip's, each
        // norm's exchange (the first tile's layer norm, then every tile's RMS norm and the
        // next tile's layer norm).
        if constexpr(kHeadTeams && !default_call)
        {
            if(!norm.head_counts)
            {
                const bool clustered = norm.clustered;
                HeadlessTeam(o_acc, arena, team);
                s_wait_tensorcnt_barrier<0>();
                if constexpr(!rotating && kPrescaleKV)
                    block_sync_lds<0>();
                HeadlessExchange(clustered);
                for(index_t i_q = 0; i_q < num_q_tiles; ++i_q)
                {
                    if constexpr(rotating)
                    {
                        const KRanges r = k_ranges(i_q);
                        for(index_t t = r.hi - r.lo + (r.hi2 - r.lo2); t > 0; --t)
                            block_sync_lds<0>();
                    }
                    HeadlessExchange(clustered);
                    if(i_q + 1 < num_q_tiles)
                        HeadlessExchange(clustered);
                }
                return;
            }
        }

        // (the entry flush, ahead of the first transfer)
        lds_flush_wait();
        if constexpr(kHeadTeams)
        {
            // A head a team: every team walks the workgroup's query tiles, on its head, and
            // between two tiles the teams normalize the rows over the heads. Up to kKSlots
            // key tiles are staged once for the workgroup: a trip issues and waits for
            // nothing, the next Q is issued kQIssueAhead trips before a tile's last (the last O
            // copy out of its rows done by then) and the tile done is staged over it as o_acc
            // takes it (SwapQO).
            static_assert(sizeof(QDataType) == sizeof(typename Problem::ODataType) &&
                              kSubQKHeaddim == kN1,
                          "O is staged over the Q rows");
            ParkNormColumns(arena, team, kRmsWeightSet, norm.rms_norm_weight, 1.f);
            ParkNormColumns(arena, team, kLnWeightSet, norm.layernorm_weight, 1.f);
            ParkNormColumns(arena, team, kLnBiasSet, norm.layernorm_bias, 0.f);
            // what O takes past a tile's trips (a Q residual starts o_acc without it)
            const float o_factor = act_on_o ? act_o_factor : 1.f;
            // a tile done: staged over its Q rows (SwapQO), copied out
            const auto store_tile_o = [&](index_t i_q, bool next) {
                SwapQO(o_acc, q_lds_view, arena, team, o_factor, true, next);
                store_o(o_acc, i_q + first_q_tile, static_cast<void*>(o_stage), true);
            };
            // the next tile's Q' (its rows landed): the layer norm, the QK gemm's registers
            // (each norm has its buffer of row sums: ExchangeRowSums)
            const auto begin_tile = [&](index_t i_q) {
                encode_q(reinterpret_cast<QDataType*>(q_region), i_q);
                FusedLayerNorm(bool_constant<default_call>{},
                               o_acc,
                               q_lds_view,
                               arena,
                               team,
                               i_q * kM0,
                               tile_norm());
                q_tile = load_tile(q_lds_read_window);
                s_wait_dscnt<0>();
            };
            // the tile done: the RMS norm (O's factor with it)
            const auto end_tile = [&](index_t i_q) {
                FusedRmsNorm(bool_constant<default_call>{},
                             o_acc,
                             arena,
                             team,
                             i_q * kM0,
                             o_factor,
                             tile_norm());
            };
            if constexpr(!rotating)
            {
                stage_tiles(nk);
                issue_q();
                s_wait_tensorcnt_barrier<0>();
                // (the barrier whatever the activation: the teams' may differ)
                if constexpr(kPrescaleKV)
                {
                    if(prescaled)
                        prescale_tiles(nk);
                    block_sync_lds<0>();
                }
                begin_tile(0);
                SwapQO(o_acc, q_lds_view, arena, team, o_factor, false, true);
                for(index_t i_q = 0; i_q < num_q_tiles; ++i_q)
                {
                    if constexpr(!default_call)
                    {
                        set_tile(i_q);
                        tile_plain(i_q);
                    }
                    const bool next = i_q + 1 < num_q_tiles;
                    const KRange kr = k_range(i_q);
                    if constexpr(!default_call)
                        seek_tile(kr.lo);
                    // (the tile's first K slice)
                    if(nk > 0)
                        prefetch_k(k_buf0);
                    // (a pass even without keys: the next Q's issue)
                    i_k = kr.lo;
                    do
                    {
                        if(i_k == q_issue_of(kr) && next)
                        {
                            // Q's region takes the next Q: the last O copy out of it done
                            s_wait_asynccnt<0>();
                            issue_q();
                        }
                        if(i_k < kr.hi)
                            trip(i_k + 1 < kr.hi);
                    } while(++i_k < kr.hi);
                    end_tile(i_q);
                    if(next)
                    {
                        s_wait_tensorcnt<0>(); // this wave's next Q rows
                        begin_tile(i_q + 1);
                        store_tile_o(i_q, true);
                    }
                    else
                        store_tile_o(i_q, false);
                }
                s_wait_tensorcnt<0>();
                s_wait_asynccnt<0>();
                return;
            }
            else
            {
                {
                    // Q kept: a team's Q regions take its tiles in turn. A tile's Q stays in
                    // its region through its trips, where its O then takes it as the residual
                    // and is staged (StoreOverQ); copied out, the region takes the Q after
                    // the next. The key tiles rotate through two K and two V buffers: a trip's
                    // head waits for the trip's K and V, issued at the last head, and issues the
                    // next trip's into the buffers the last trip read.
                    static_assert(Layout::kKeptQBytes >= Layout::kTeamBytes &&
                                      Layout::kKSlots >= Layout::kKeptKSlots + 2,
                                  "a Q region of key slots");
                    char* const head_block = arena + team * Layout::kHeadStride;
                    const auto x_region    = [&](index_t i_tile) {
                        return reinterpret_cast<QDataType*>(
                            (i_tile & 1) ? head_block + Layout::kKeptQOffset : q_region);
                    };
                    index_t kv_first  = 0;
                    const auto k_slot = [&](index_t ahead) {
                        return reinterpret_cast<KDataType*>(head_block + Layout::kKResOffset +
                                                            ((kv_first + ahead) & 1) *
                                                                Layout::kKStride);
                    };
                    const auto v_slot = [&](index_t ahead) {
                        return reinterpret_cast<VDataType*>(
                            head_block + Layout::kVResOffset +
                            (Layout::kKeptVSlot0 + ((kv_first + ahead) & 1)) * Layout::kVStride);
                    };
                    issue_q(x_region(0));
                    if constexpr(ranged_issue)
                    {
                        issue_k(k_slot(0));
                        issue_v(v_slot(0));
                    }
                    else
                    {
                        issue_v(v_slot(0));
                        issue_k(k_slot(0));
                    }
                    s_wait_tensorcnt_barrier<0>();
                    encode_q(x_region(0), 0);
                    BeginOverQ(bool_constant<default_call>{},
                               o_acc,
                               q_tile,
                               x_region(0),
                               arena,
                               team,
                               0,
                               o_factor,
                               tile_norm());
                    for(index_t i_q = 0; i_q < num_q_tiles; ++i_q)
                    {
                        if constexpr(!default_call)
                        {
                            set_tile(i_q);
                            tile_plain(i_q);
                        }
                        const bool next = i_q + 1 < num_q_tiles;
                        KRange kr;
                        {
                            const KRanges r = k_ranges(i_q);
                            kr              = first_range(r);
                            i_k             = r.lo;
                        }
                        // (the tile's ranges of key tiles, one after the other)
                        for(;;)
                        {
                            // the trip that issues the next Q (none past the last tile)
                            const index_t q_trip = next ? q_issue_of(kr) : -2;
                            // (a pass even without keys: the next Q's issue)
                            do
                            {
                                const bool run = i_k < kr.hi;
                                if(run)
                                {
                                    // This trip's V and K landed. The trip past the next Q's
                                    // issue: that Q, issued after V and K, may still be on its way
                                    // (the transfers retire in issue order), and the next head
                                    // waits for it with its own V and K.
                                    if(i_k == q_trip + 1)
                                        s_wait_tensorcnt<kQBands>();
                                    else
                                        s_wait_tensorcnt<0>();
                                    // The trip that issues the next Q: the O copy out of its
                                    // region done. Here, where none of this wave's transfers is
                                    // under way: the wait for the copy waits for the transfers as
                                    // well.
                                    if(i_k == q_trip)
                                        s_wait_asynccnt<0>();
                                    block_sync_lds<0>();
                                    if constexpr(ranged_issue)
                                    {
                                        issue_k(k_slot(1));
                                        issue_v(v_slot(1));
                                    }
                                    else
                                    {
                                        issue_v(v_slot(1));
                                        issue_k(k_slot(1));
                                    }
                                    prefetch_k(k_slot(0));
                                }
                                if(i_k == q_trip)
                                {
                                    if(!run)
                                        s_wait_asynccnt<0>();
                                    issue_q(x_region(i_q + 1));
                                }
                                if(run)
                                {
                                    k_buf0 = k_slot(0);
                                    k_buf1 = k_slot(1);
                                    v_buf0 = v_slot(0);
                                    trip(false);
                                    kv_first ^= 1;
                                }
                            } while(++i_k < kr.hi);
                            if constexpr(two_ranges)
                            {
                                if(kr.lo > kr.hi)
                                {
                                    const KRanges r = k_ranges(i_q);
                                    kr              = {r.lo2, r.hi2};
                                    i_k             = r.lo2;
                                    continue;
                                }
                            }
                            break;
                        }
                        end_tile(i_q);
                        StoreOverQ(o_acc, x_region(i_q), arena, team);
                        if(next)
                        {
                            s_wait_tensorcnt<0>(); // this wave's next Q rows
                            encode_q(x_region(i_q + 1), i_q + 1);
                            BeginOverQ(bool_constant<default_call>{},
                                       o_acc,
                                       q_tile,
                                       x_region(i_q + 1),
                                       arena,
                                       team,
                                       (i_q + 1) * kM0,
                                       o_factor,
                                       tile_norm());
                        }
                        // (the staged O leaves behind the next tile's start, which reads its own
                        // Q region: the flush ahead of the copy then has little left to wait for)
                        store_o(o_acc, i_q + first_q_tile, static_cast<void*>(x_region(i_q)), true);
                    }
                    s_wait_tensorcnt<0>();
                    s_wait_asynccnt<0>();
                    return;
                }
            }
        }

        if constexpr(kResident)
        {
            static_assert(sizeof(QDataType) == sizeof(typename Problem::ODataType) &&
                              kSubQKHeaddim == kN1,
                          "O is staged over the Q rows");
            if(nk > Layout::kKSlots)
            {
                // More key tiles than the LDS holds: a query tile takes the key tiles a chunk of
                // kKSlots at a time, each staged for every team at once. The teams stay in step
                // (three barriers a chunk: every wave done with the last chunk, the chunk landed,
                // the chunk scaled), a team past its last query tile only keeping the barriers.
                const index_t steps = team_share + (team_extra > 0 ? 1 : 0);
                bool k_slice_read   = false;
                for(index_t i_q = 0; i_q < steps; ++i_q)
                {
                    const bool mine = i_q < num_q_tiles;
                    if(mine)
                    {
                        s_wait_asynccnt<0>(); // the last O copy out of this wave's Q rows
                        issue_q();
                        clear_tile(o_acc);
                        if constexpr(!default_call)
                            tile_plain(i_q);
                    }
                    for(index_t t0 = 0; t0 < nk; t0 += Layout::kKSlots)
                    {
                        const index_t tiles = min(index_t{Layout::kKSlots}, nk - t0);
                        block_sync_lds<0>();
                        stage_tiles(tiles);
                        s_wait_tensorcnt_barrier<0>();
                        prescale_tiles(tiles);
                        block_sync_lds<0>();
                        if(mine)
                        {
                            if(t0 == 0)
                            {
                                encode_q(reinterpret_cast<QDataType*>(q_region), i_q);
                                q_tile = load_tile(q_lds_read_window);
                            }
                            // (the chunk's tiles this query tile takes)
                            for(index_t range = 0; range < (two_ranges ? 2 : 1); ++range)
                            {
                                const KRanges kr    = k_ranges(i_q);
                                const index_t first = max(t0, range ? kr.lo2 : kr.lo);
                                const index_t last  = min(t0 + tiles, range ? kr.hi2 : kr.hi);
                                if(first >= last)
                                    continue;
                                walk_tiles(tiles);
                                if constexpr(!default_call)
                                    seek_tile(first - t0);
                                // (the last trip read the first slice of a tile since restaged,
                                // and left the read window a slice on)
                                if constexpr(k0_loops > 1)
                                {
                                    if(k_slice_read)
                                        move_tile_window(k_lds_read_window, {0, -kK0});
                                }
                                k_slice_read = true;
                                prefetch_k(k_buf0);
                                for(i_k = first; i_k < last; ++i_k)
                                {
                                    if constexpr(!default_call)
                                        set_tile(i_q);
                                    trip();
                                }
                            }
                        }
                    }
                    if(mine)
                    {
                        if constexpr(kActFactorOnO && !kPrescaleKV)
                            if(act_on_o)
                            {
                                const float f = act_o_factor;
                                tile_elementwise_inout([&](auto& o) { o *= f; }, o_acc);
                            }
                        s_wait_dscnt<0>(); // Q read: its rows take this wave's O
                        store_o_tile(o_acc, i_q);
                    }
                }
                s_wait_tensorcnt<0>();
                s_wait_asynccnt<0>();
                return;
            }
        }

        if constexpr(kResident)
        {
            // prologue: the first team stages every key tile, each team its Q_0; every transfer
            // landed (the workgroup's only barrier). A team past the batch's last query tile
            // is done.
            if constexpr(kBatchRun)
            {
                // (A workgroup on a run of batches: a batch whose keys the last batch left
                // staged and scaled stages nothing and meets at no barrier; one with other
                // keys waits for every wave to be done with the last ones first.)
                if(!keys_staged && later_batch)
                    block_sync_lds<0>();
                if(!keys_staged)
                    stage_tiles(nk);
                if(num_q_tiles > 0)
                    issue_q();
                if(keys_staged)
                    s_wait_tensorcnt<0>();
                else
                {
                    s_wait_tensorcnt_barrier<0>();
                    if constexpr(kPrescaleKV)
                    {
                        if(prescaled)
                            prescale_tiles(nk);
                        block_sync_lds<0>();
                    }
                }
            }
            else
            {
                stage_tiles(nk);
                if(num_q_tiles > 0)
                    issue_q();
                s_wait_tensorcnt_barrier<0>();
                if constexpr(kPrescaleKV)
                {
                    if(prescaled)
                        prescale_tiles(nk);
                    block_sync_lds<0>();
                }
            }
            if(num_q_tiles <= 0)
                return;
        }
        else
        {
            // prologue: Q_0, V of the first two trips, K of the first three; every transfer
            // landed
            issue_q();
            if constexpr(ranged_issue)
            {
                // (each V after its K: issue_v)
                issue_k(k_buf0);
                issue_v(v_buf0);
                issue_k(k_buf1);
                issue_v(v_buf1);
                issue_k(k_buf2);
            }
            else
            {
                issue_v(v_buf0);
                issue_v(v_buf1);
                issue_k(k_buf0);
                issue_k(k_buf1);
                issue_k(k_buf2);
            }
            s_wait_tensorcnt_barrier<0>();
        }
        encode_q(reinterpret_cast<QDataType*>(q_region), 0);
        q_tile = load_tile(q_lds_read_window);
        // (resident: read, before a trip issues the next Q over these rows)
        if constexpr(kResident)
            s_wait_dscnt<0>();
        KRange kr; // this query tile's key tiles
        {
            const KRanges r = k_ranges(0);
            kr              = first_range(r);
            i_k             = r.lo;
        }
        if constexpr(kResident && !default_call)
            seek_tile(i_k);
        prefetch_k(k_buf0);

        clear_tile(o_acc);
        if constexpr(!default_call)
            tile_plain(0);
        index_t i_q                      = 0; // query tile of this trip
        [[maybe_unused]] index_t i_total = 0;
        // the buffers move down a trip, this trip's becoming the free ones
        const auto next_buffers = [&]() {
            if constexpr(!kResident)
            {
                KDataType* const k_done = k_buf0;
                k_buf0                  = k_buf1;
                k_buf1                  = k_buf2;
                k_buf2                  = k_buf3;
                k_buf3                  = k_done;
                VDataType* const v_done = v_buf0;
                v_buf0                  = v_buf1;
                v_buf1                  = v_buf2;
                v_buf2                  = v_done;
            }
        };
        const auto more_trips = [&]() {
            if constexpr(default_call)
                return ++i_total < num_total;
            else
                return i_q < num_q_tiles;
        };
        do
        {
            if constexpr(!kResident)
            {
                // every transfer but the last head's V and K landed (transfers retire in issue
                // order; a Q issued after the V and K is waited for with its V): this trip's V and
                // K and the next trip's K; every wave is done with the last trip's buffers, which
                // take V two trips ahead and K three
                s_wait_tensorcnt<2>();
                // (the trip that issues the next Q: every wave's O copy out of Q's region is
                // done by the barrier, not this wave's alone, since the rows a wave stages O
                // in are not the rows its Q transfer writes)
                if(i_k == q_issue_of(kr))
                    s_wait_asynccnt<0>();
                block_sync_lds<0>();
                issue_v(v_buf2);
                issue_k(k_buf3);
            }
            if(i_k == q_issue_of(kr))
            {
                // Q's region takes the next Q: the last O copy out of it done
                s_wait_asynccnt<0>();
                if(i_q + 1 < num_q_tiles)
                    issue_q();
            }

            if constexpr(!default_call)
                set_tile(i_q);
            // (the general copy's resident tiles: a query tile's last trip reads no K slice
            // ahead, the next query tile's first key tile being another)
            if constexpr(kResident && !default_call)
                trip(i_k + 1 < kr.hi);
            else
                trip();

            // (The general copy: a trip that is not its range's last tests no more than that
            // of its query tile's key tiles, and is done. Where the key tiles rotate that is
            // the expected trip: what a tile's end needs gives way to what every trip holds.)
            if constexpr(ranged_issue)
            {
                if(__builtin_expect(i_k + 1 != kr.hi, 1))
                {
                    ++i_k;
                    next_buffers();
                    continue;
                }
            }
            else if constexpr(!default_call)
            {
                if(i_k + 1 != kr.hi)
                {
                    ++i_k;
                    next_buffers();
                    continue;
                }
            }
            // (the end of the tile's first range of two is not the tile's)
            [[maybe_unused]] const bool range_done =
                two_ranges && i_k + 1 == kr.hi && kr.lo > kr.hi;
            const bool tile_done = i_k + 1 == kr.hi && !range_done;
            if(tile_done)
            {
                if(i_q + 1 < num_q_tiles)
                {
                    if constexpr(kResident)
                    {
                        // the next Q into registers: the wave's own rows, which then take its O
                        s_wait_tensorcnt<0>();
                        encode_q(reinterpret_cast<QDataType*>(q_region), i_q + 1);
                        q_tile = load_tile(q_lds_read_window);
                        s_wait_dscnt<0>();
                    }
                    else
                    {
                        // the next Q into registers: a head has waited for it two heads after
                        // its issue, else it is waited for here
                        if(i_k < q_issue_of(kr) + 2)
                            s_wait_tensorcnt_barrier<0>();
                        encode_q(reinterpret_cast<QDataType*>(q_region), i_q + 1);
                        q_tile = load_tile(q_lds_read_window);
                        block_sync_lds<0>(); // every wave read Q: its region takes the O shuffle
                    }
                }
                if constexpr(kActFactorOnO && !kPrescaleKV)
                    if(act_on_o)
                    {
                        const float f = act_o_factor;
                        tile_elementwise_inout([&](auto& o) { o *= f; }, o_acc);
                    }
                store_o_tile(o_acc, i_q);
                clear_tile(o_acc);
                ++i_q;
            }
            if constexpr(default_call)
                i_k = i_k + 1 == nk ? 0 : i_k + 1;
            else if(tile_done)
            {
                // the next query tile's key tiles (the first one's past the last)
                if(i_q < num_q_tiles)
                    tile_plain(i_q);
                const KRanges r = k_ranges(i_q < num_q_tiles ? i_q : 0);
                kr              = first_range(r);
                i_k             = r.lo;
                if constexpr(kResident)
                {
                    seek_tile(i_k);
                    if(i_q < num_q_tiles)
                        prefetch_k(k_buf0);
                }
            }
            else if(range_done)
            {
                // (the tile's second range: resident, its first K slice)
                const KRanges r = k_ranges(i_q);
                kr              = {r.lo2, r.hi2};
                i_k             = r.lo2;
                if constexpr(kResident)
                {
                    seek_tile(i_k);
                    prefetch_k(k_buf0);
                }
            }
            else
                ++i_k;
            next_buffers();
        } while(more_trips());

        // the transfers past the last trip, before the workgroup's LDS goes to another
        s_wait_tensorcnt<0>();
        s_wait_asynccnt<0>();
    }
};

} // namespace ck_tile
