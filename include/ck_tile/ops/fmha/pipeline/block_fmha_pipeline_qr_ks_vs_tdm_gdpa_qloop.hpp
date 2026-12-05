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
struct QrTdmGdpaQLoopLdsArenaLayout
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
    static constexpr index_t kArenaBytes = integer_least_multiple(kV2Offset + kVBytes, 1024);
    // three workgroups on a WGP (the pipeline's kBlockPerCu): a third of its LDS each, which
    // the pipeline checks (QrTdmGdpaResidentLdsArenaLayout derives from this one)
    static constexpr index_t kStreamArenaBudget = 320 * 1024 / 3;
};

// The resident-K/V arena: one workgroup of kTeams teams (4 waves each) takes a WGP's whole LDS.
// Every key tile of a batch of up to kKSlots * kN0 keys is staged once ([K tiles][V tiles]) and
// read by every team; behind them each team has a Q / O region.
//
// kHeadTeams (the mega kernel): a team takes a head of its own, every team the same query
// tiles, so each team stages its head's key tiles ([K tiles][V tiles], kHeadStride apart, up to
// kKSlots * kN0 keys at a time), and behind the Q / O regions the teams exchange their heads'
// row sums (two buffers of kNormSums sums of kM0 rows a team, taken in turn).
template <typename Problem,
          typename QPadding,
          typename KPadding,
          typename VPadding,
          bool kHeadTeams_ = false>
struct QrTdmGdpaResidentLdsArenaLayout
    : QrTdmGdpaQLoopLdsArenaLayout<Problem, QPadding, KPadding, VPadding>
{
    using Stream   = QrTdmGdpaQLoopLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;
    using PingPong = typename Stream::PingPong;
    using Shape    = typename Stream::Shape;

    static constexpr index_t kTeams  = 3; // BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy's
    static constexpr bool kHeadTeams = kHeadTeams_;
    // key tiles staged at once: a batch's 384 keys (codegen's GFX125_GDPA_RESIDENT_MAX_KEYS);
    // a team's 128 with a head a team
    static constexpr index_t kKSlots = (kHeadTeams ? 128 : 384) / Shape::kN0;
    static constexpr index_t kKStride =
        integer_least_multiple(Stream::kKBytes, PingPong::kKAlignment);
    static constexpr index_t kVStride =
        integer_least_multiple(Stream::kVBytes, Stream::kRegionAlignment);
    static constexpr index_t kKResOffset = 0;
    static constexpr index_t kVResOffset =
        integer_least_multiple(kKSlots * kKStride, Stream::kRegionAlignment);
    // O staged at Q's row stride (Q's rows with QPadding's pad): a wave stages its O rows over
    // the Q rows it read (the QK and the PV gemm give a wave the same rows), so no wave writes
    // a row another has yet to read and a team needs no barrier
    static constexpr index_t kORowStride =
        (Stream::kORowBytes + (QPadding::kEnabled ? QPadding::kPadBytes : 0)) /
        static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kOBytes =
        Shape::kM0 * kORowStride * static_cast<index_t>(sizeof(typename Problem::ODataType));
    // (Q's LDS rows: kM0 - 1 strides and a row)
    static_assert(Stream::kQBytes == ((Shape::kM0 - 1) * kORowStride + Shape::kN1) *
                                         static_cast<index_t>(sizeof(typename Problem::ODataType)),
                  "O is staged over Q's rows");
    // a head's key tiles (kHeadTeams: one block a team)
    static constexpr index_t kHeadStride =
        integer_least_multiple(kVResOffset + kKSlots * kVStride, Stream::kRegionAlignment);
    // Q kept (BlockFmhaPipelineQRKSVSTdmGdpaMegaPolicy::kQKept): a team's second Q region, its
    // last two K slots and first two V slots; K streams through its first two slots, V through
    // its last two
    static constexpr index_t kKeptKSlots  = 2;
    static constexpr index_t kKeptVSlot0  = 2;
    static constexpr index_t kKeptQOffset = kKResOffset + kKeptKSlots * kKStride;
    static constexpr index_t kKeptQBytes  = kVResOffset + kKeptVSlot0 * kVStride - kKeptQOffset;
    static constexpr index_t kTeamOffset  = (kHeadTeams ? kTeams : 1) * kHeadStride;
    static constexpr index_t kTeamBytes =
        integer_least_multiple(max(Stream::kQBytes, kOBytes), Stream::kRegionAlignment);
    // the teams' row sums (kHeadTeams)
    static constexpr index_t kNormSums   = 2; // a layer norm's sum and sum of squares
    static constexpr index_t kNormBufs   = 2;
    static constexpr index_t kNormOffset = kTeamOffset + kTeams * kTeamBytes;
    static constexpr index_t kNormBufSize =
        kNormSums * kTeams * Shape::kM0 * static_cast<index_t>(sizeof(float));
    static constexpr index_t kArenaBudget =
        320 * 1024; // a WGP's LDS
                    // ... and each team keeps its norm arguments here between the tiles (kParkBytes
                    // a team)
    static constexpr index_t kParkOffset = kNormOffset + kNormBufs * kNormBufSize;
    static constexpr index_t kParkBytes  = 64;
    // ... and its head's RMS norm weights (a value a column of O)
    static constexpr index_t kWeightOffset = kParkOffset + kTeams * kParkBytes;
    static constexpr index_t kWeightBytes =
        Shape::kN1 * static_cast<index_t>(sizeof(typename Problem::ODataType));
    static constexpr index_t kArenaBytes = integer_least_multiple(
        kNormOffset +
            (kHeadTeams ? kNormBufs * kNormBufSize + kTeams * (kParkBytes + kWeightBytes) : 0),
        1024);
    static_assert(kArenaBytes <= kArenaBudget);
};

} // namespace detail

struct BlockFmhaPipelineQRKSVSTdmGdpaQLoopPolicy : BlockFmhaPipelineQRKSVSTdmPingPongPolicy
{
    // teams of a workgroup (see BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy)
    static constexpr index_t kTeams = 1;

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout =
        detail::QrTdmGdpaQLoopLdsArenaLayout<Problem, QPadding, KPadding, VPadding>;
};

// BlockFmhaPipelineQRKSVSTdmGdpaQLoop with K and V resident (batches of up to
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

// The mega kernel: BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy's workgroup with a head a team
// (kHeadTeams: nhead_q == kTeams), every team on the same query tiles, so the workgroup holds a
// query row's every head and normalizes it:
//   O = RMSNorm(GDPA(Q', K, V) [+ Q']) [+ residual], Q' = Q or LayerNorm(Q),
// both norms over a row's kTeams * kN1 values, with the weights, bias and eps of
// QrTdmGdpaRowNormArgs.
// kAffine: the norms take their arguments, weights (the layer norm a bias too) and the residual
// past the RMS norm; without it their code is not compiled in (its registers would cost every
// call). kStreamKV: the key tiles stream through a team's slots (any number of keys);
// without it a team keeps them staged (up to LdsArenaLayout::kKSlots key tiles a batch).
template <bool kQResidual_ = false,
          bool kLayerNorm_ = false,
          bool kAffine_    = false,
          bool kStreamKV_  = false,
          bool kQKept_     = false>
struct BlockFmhaPipelineQRKSVSTdmGdpaMegaPolicy : BlockFmhaPipelineQRKSVSTdmPingPongPolicy
{
    static constexpr index_t kTeams  = 3;
    static constexpr bool kHeadTeams = true;
    static constexpr bool kQResidual = kQResidual_;
    static constexpr bool kLayerNorm = kLayerNorm_;
    static constexpr bool kAffine    = kAffine_;
    static constexpr bool kStreamKV  = kStreamKV_;
    // The residual past the RMS norm is Q itself (the rows the kernel reads: the layer norm's
    // input), or there is none. A team then keeps a tile's Q in LDS until its O takes it, in a
    // second Q region made of four of its key slots: no residual is read from memory, and the
    // layer norm runs in registers. Its keys stream through the two K and two V buffers left.
    static constexpr bool kQKept = kQKept_;
    static_assert(!kQKept || (kStreamKV && kAffine),
                  "Q kept: the keys stream, the norms' arguments");

    template <typename Problem,
              typename QPadding = LdsPaddingConfigQ<Problem>,
              typename KPadding = LdsPaddingConfigK<Problem>,
              typename VPadding = LdsPaddingConfigV<Problem>>
    using LdsArenaLayout =
        detail::QrTdmGdpaResidentLdsArenaLayout<Problem, QPadding, KPadding, VPadding, true>;
};

// The mega kernel's norms: a weight (and bias) a column of this wave's head, kN1 values of the
// tensors' type each, or null (1 and 0).
struct QrTdmGdpaRowNormArgs
{
    const void* rms_norm_weight  = nullptr;
    const void* layernorm_weight = nullptr;
    const void* layernorm_bias   = nullptr;
    // the residual added past the RMS norm, or null: this (batch, head)'s rows from the
    // workgroup's first on (residual_rows of them), residual_stride elements apart
    const void* residual    = nullptr;
    index_t residual_stride = 0;
    index_t residual_rows   = 0;
    float rms_norm_eps      = 1e-5f;
    float layernorm_eps     = 1e-5f;
};

namespace detail {
// (the policies whose norms take arguments: kAffine)
template <typename Policy, typename = void>
struct qr_tdm_gdpa_norm_args : std::false_type
{
};
template <typename Policy>
struct qr_tdm_gdpa_norm_args<Policy, std::void_t<decltype(Policy::kAffine)>>
    : std::bool_constant<Policy::kAffine>
{
};
template <typename Policy, typename = void>
struct qr_tdm_gdpa_stream_kv : std::false_type
{
};
template <typename Policy>
struct qr_tdm_gdpa_stream_kv<Policy, std::void_t<decltype(Policy::kStreamKV)>>
    : std::bool_constant<Policy::kStreamKV>
{
};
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
// stored as its last key tile completes. With few keys per batch (256, say)
// a workgroup per query tile spends a third of its time starting and finishing a tile.
//
// With BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy (kTeams > 1) a workgroup is kTeams teams of
// the tile's 4 waves on a WGP of its own, and K and V are resident: every key tile of the batch
// is staged once and read by every team, so a trip issues and waits for nothing and has no
// barrier (the K / V transfers of every trip cost 11% at 256 keys, the gfx1250 at its
// power limit). The workgroup's query tiles are split evenly between the teams; a wave
// transfers the Q rows it reads and stages its O over them. A batch of more keys than the LDS
// holds is staged a chunk at a time. gfx1250 at its power limit, 768 x 256 keys x 3 heads, d128
// bf16: 12288 queries a batch and 5252 both -13% against the streaming q-loop.
template <typename Problem_,
          typename Policy_          = BlockFmhaPipelineQRKSVSTdmGdpaQLoopPolicy,
          typename LdsReadSchedule_ = QrTdmPingPongLdsReadSchedule<>>
struct BlockFmhaPipelineQRKSVSTdmGdpaQLoop
    : BlockFmhaPipelineQRKSVSTdmPingPong<Problem_, Policy_, LdsReadSchedule_>
{
    using PingPong = BlockFmhaPipelineQRKSVSTdmPingPong<Problem_, Policy_, LdsReadSchedule_>;
    using Base     = typename PingPong::Base;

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
    // (resident: 32, a (batch, head) of 12288 queries a workgroup, K and V staged
    // once for it; 5252 and 12288 queries at 4 .. 32: the more the faster)
    static constexpr index_t kTeamQTiles = kResident ? 32 : 8;
    // a head a team (the mega kernel): the teams take the same query tiles, each its head
    static constexpr bool kHeadTeams         = detail::qr_tdm_gdpa_head_teams<Policy>::value;
    using NormArgs                           = QrTdmGdpaRowNormArgs; // (RunQTiles')
    static constexpr index_t kQTilesPerBlock = kHeadTeams ? kTeamQTiles : kTeamQTiles * kTeams;
    // three workgroups per WGP (the arena takes a third of the LDS), one wave per SIMD each
    // (resident: one workgroup of three teams): the kernel's launch bound holds the registers
    // to three waves per SIMD (at the default two the compiler took 338 VGPRs, two waves, +12%
    // at 256 keys)
    static constexpr index_t kBlockPerCu = 3;
    // the next Q is issued this many trips before a query tile's last (a trip head waits for
    // the transfers of two heads before it, so at three the Q has landed by the last trip's)
    static constexpr index_t kQIssueAhead = 3;
    // how many WMMAs ahead of its WMMA a B-operand read is issued, QK and PV gemm (measured
    // on gfx1250 at 256 keys)
    // (resident: every read of a gemm ahead of its WMMAs, -1.3% / -1.9% at 12288 / 5252 queries)
    // (a head a team with its keys streaming, kStreamKV: as the streaming q-loop)
    static constexpr bool kKvStaged = kResident && !detail::qr_tdm_gdpa_stream_kv<Policy>::value;
    static constexpr index_t kQkReadAheadWmma = kKvStaged ? 16 : 8;
    static constexpr index_t kPvReadAheadWmma = kKvStaged ? 16 : 12;

    static_assert(!Base::kIsSoftmax, "qr_tdm_gdpa_qloop: GDPA only");
    static_assert(
        [] {
            if constexpr(kResident)
                return Policy::template LdsArenaLayout<Problem>::kTeams == kTeams;
            else
                return true;
        }(),
        "qr_tdm_gdpa_qloop: the arena holds a Q / O region a team");
    static_assert(kResident || Policy::template LdsArenaLayout<Problem>::kArenaBytes <=
                                   Policy::template LdsArenaLayout<Problem>::kStreamArenaBudget,
                  "qr_tdm_gdpa_qloop: three workgroups on a WGP");
    // its own main loop: of qr_tdm_pingpong's schedule only the two V buffers carry over
    static_assert(PingPong::kDoubleV && kNWarp == 1,
                  "qr_tdm_gdpa_qloop: the double-V 128-row tile");
    static_assert(!FmhaMask::IsMasking, "qr_tdm_gdpa_qloop: no mask");

    // Stores a query tile's O: staged in LDS (o_lds) in the O tile's distribution, then copied
    // to o_dram_window with async_store_tile_from_lds, each wave the rows it staged (so the
    // wave waits on its own LDS writes only). Rows and columns past o_dram_window's tensor are
    // not written (bounds checked only for a tile that crosses them). The copy is in flight on
    // return (ASYNCcnt): the caller waits before o_lds is written again.

    template <typename ODramWindow, typename OAccTile>
    CK_TILE_DEVICE static void StoreOTile(ODramWindow& o_dram_window,
                                          const OAccTile& o_acc_tile,
                                          void* o_lds,
                                          bool staged = false)
    {
        using ODataType = remove_cvref_t<typename ODramWindow::DataType>;
        using Layout    = typename Policy::template LdsArenaLayout<Problem>;
        // the O tile's rows: m * kMWarp * kWarpM + w * kWarpM + [0, kWarpM), m < kMIter, for
        // wave w
        using OEncoding          = typename OAccTile::StaticTileDistribution::DstrEncode;
        constexpr index_t kMIter = OEncoding::hs_lengthss_[number<0>{}][number<0>{}];
        constexpr index_t kMWarp = OEncoding::hs_lengthss_[number<0>{}][number<1>{}];
        constexpr index_t kWarpM = kM0 / (kMIter * kMWarp);
        static_assert(OEncoding::ps_to_rhss_major_[number<0>{}][number<0>{}] == 1 &&
                          OEncoding::ps_to_rhss_minor_[number<0>{}][number<0>{}] == 1,
                      "the wave index selects the M warp of the O tile");
        constexpr index_t kVec    = Layout::kOVec;
        constexpr index_t kLanesN = kN1 / kVec;
        constexpr index_t kLanesM = get_warp_size() / kLanesN;
        static_assert(kN1 % kVec == 0 && get_warp_size() % kLanesN == 0 && kWarpM % kLanesM == 0);

        auto o_lds_view = make_tensor_view<address_space_enum::lds>(
            static_cast<ODataType*>(o_lds),
            make_naive_tensor_descriptor(make_tuple(number<kM0>{}, number<kN1>{}),
                                         make_tuple(number<Layout::kORowStride>{}, number<1>{}),
                                         number<kVec>{},
                                         number<1>{}));
        auto o_lds_write_window = make_tile_window(o_lds_view,
                                                   make_tuple(number<kM0>{}, number<kN1>{}),
                                                   {0, 0},
                                                   o_acc_tile.get_tile_distribution());
        // 16-byte vectors along a row, the wave's rows as in the O tile
        auto o_lds_copy_window = make_tile_window(
            o_lds_view,
            make_tuple(number<kM0>{}, number<kN1>{}),
            {0, 0},
            make_static_tile_distribution(tile_distribution_encoding<
                                          sequence<>,
                                          tuple<sequence<kMIter, kMWarp, kWarpM / kLanesM, kLanesM>,
                                                sequence<kLanesN, kVec>>,
                                          tuple<sequence<1>, sequence<1, 2>>,
                                          tuple<sequence<1>, sequence<3, 0>>,
                                          sequence<1, 1, 2>,
                                          sequence<0, 2, 1>>{}));

        // (staged: the caller staged the tile already, o_acc_tile is not it)
        if(!staged)
            store_tile(o_lds_write_window, cast_tile<ODataType>(o_acc_tile));
        s_wait_dscnt<0>();
        // a tile inside O (all but a batch's last) copies without the per-access bounds check
        const auto o_lengths =
            o_dram_window.get_bottom_tensor_view().get_tensor_descriptor().get_lengths();
        const auto o_origin = o_dram_window.get_window_origin();
        if(o_origin[number<0>{}] + kM0 <= o_lengths[number<0>{}] &&
           o_origin[number<1>{}] + kN1 <= o_lengths[number<1>{}])
            async_store_tile_from_lds(o_dram_window, o_lds_copy_window, bool_constant<false>{});
        else
            async_store_tile_from_lds(o_dram_window, o_lds_copy_window);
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

    // The activation's constant factor (attention_activation_out_factor) goes on O, once per query
    // tile, instead of on every score; P is then 2 / scale_s times larger, which a bf16 P holds
    // (fp16 would overflow at much smaller scores, so it takes the factor on P).
    static constexpr bool kActFactorOnO = std::is_same_v<typename Problem::PDataType, bf16_t>;
    // Resident K / V are scaled as they are staged, once a workgroup: K by
    // attention_activation_prescale (the activation then takes a packed operation less a pair
    // of scores) and V by the output factor (no pass over O at a query tile's end). Each is
    // rounded to its type once more.
    static constexpr bool kPrescaleKV = kResident && kActFactorOnO;

    // A head a team: the teams' sums of this wave's rows, exchanged through LDS. Each team
    // writes its head's partial sums (kSums tensors of a value a row, every lane of a row the
    // same) to its slot of buffer `event & 1`, and past a barrier adds the other teams'. The
    // buffers alternate by event (a query tile's layer norm, then its RMS norm): a team writes
    // a buffer again two barriers later, when every team has read it.
    template <typename... Sums>
    CK_TILE_DEVICE static void
    ExchangeRowSums(char* arena, index_t team, index_t event, Sums&... sums)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        static_assert(sizeof...(Sums) <= Layout::kNormSums);
        float* const buf       = reinterpret_cast<float*>(arena + Layout::kNormOffset +
                                                    (event & 1) * Layout::kNormBufSize);
        const auto slot_window = [&](index_t i_sum, index_t i_team, const auto& sum) {
            auto view = make_naive_tensor_view<address_space_enum::lds>(
                buf + (i_sum * kTeams + i_team) * kM0,
                make_tuple(number<kM0>{}),
                make_tuple(number<1>{}),
                number<1>{},
                number<1>{});
            return make_tile_window(
                view, make_tuple(number<kM0>{}), {0}, sum.get_tile_distribution());
        };
        index_t i_sum    = 0;
        const auto store = [&](const auto& sum) {
            auto window = slot_window(i_sum++, team, sum);
            store_tile(window, sum);
        };
        (store(sums), ...);
        block_sync_lds<0>();
        for(index_t d = 1; d < kTeams; ++d)
        {
            const index_t other = team + d < kTeams ? team + d : team + d - kTeams;
            i_sum               = 0;
            const auto add      = [&](auto& sum) {
                auto window     = slot_window(i_sum++, other, sum);
                const auto part = load_tile(window);
                tile_elementwise_inout([](auto& a, const auto& b) { a += b; }, sum, part);
            };
            (add(sums), ...);
        }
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
    // a tile's end needs them (in registers, they and the addresses the compiler derives from
    // them ahead of the loop would not fit beside the trips' operands).
    CK_TILE_DEVICE static void
    ParkNormArgs(char* arena, index_t team, const QrTdmGdpaRowNormArgs& norm)
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;
        static_assert(sizeof(QrTdmGdpaRowNormArgs) <= Layout::kParkBytes);
#if defined(__gfx125__)
        auto* slot = to_lds(reinterpret_cast<QrTdmGdpaRowNormArgs*>(arena + Layout::kParkOffset +
                                                                    team * Layout::kParkBytes));
        *slot      = norm;
        // (a zero the compiler does not know: ParkedZero)
        static_assert(sizeof(QrTdmGdpaRowNormArgs) + sizeof(float) <= Layout::kParkBytes);
        *to_lds(reinterpret_cast<float*>(arena + Layout::kParkOffset + team * Layout::kParkBytes +
                                         sizeof(QrTdmGdpaRowNormArgs))) = 0.f;
        s_wait_dscnt<0>();
#else
        ignore = arena;
        ignore = team;
        ignore = norm;
#endif
    }
    // 0, read from LDS (see MegaSwapQO)
    CK_TILE_DEVICE static float ParkedZero(char* arena, index_t team)
    {
#if defined(__gfx125__)
        using Layout                     = typename Policy::template LdsArenaLayout<Problem>;
        const volatile float* const zero = to_lds(
            reinterpret_cast<float*>(arena + Layout::kParkOffset + team * Layout::kParkBytes +
                                     sizeof(QrTdmGdpaRowNormArgs)));
        return *zero;
#else
        ignore = arena;
        ignore = team;
        return 0.f;
#endif
    }
    // one of the norm arguments parked (volatile: a read each time, never the value parked)
    template <typename T>
    CK_TILE_DEVICE static T NormArgOf(char* arena, index_t team, T QrTdmGdpaRowNormArgs::*arg)
    {
#if defined(__gfx125__)
        using Layout              = typename Policy::template LdsArenaLayout<Problem>;
        const volatile auto* slot = to_lds(reinterpret_cast<QrTdmGdpaRowNormArgs*>(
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

    // A head a team, kAffine: the team's first wave copies its head's RMS norm weights to LDS
    // (1 without weights), where MegaSwapQO reads them: no load from memory at a tile's end.
    // The workgroup's next barrier publishes them.
    CK_TILE_DEVICE static void ParkRmsWeights(char* arena, index_t team, const void* weights)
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
                           ? type_convert<ODataType>(1.f)
                           : static_cast<const ODataType*>(weights)[lane * kNormLaneN + j];
            auto* slot = to_lds(reinterpret_cast<Vec*>(arena + Layout::kWeightOffset +
                                                       team * Layout::kWeightBytes)) +
                         lane;
            *slot = v;
            s_wait_dscnt<0>();
        }
#else
        ignore = arena;
        ignore = team;
        ignore = weights;
#endif
    }
    // the parked weights of this lane's kNormLaneN columns of slice s, as fp32
    CK_TILE_DEVICE static auto ParkedRmsWeights(char* arena, index_t team, index_t s)
    {
        array<float, kNormLaneN> columns;
#if defined(__gfx125__)
        using Layout              = typename Policy::template LdsArenaLayout<Problem>;
        using ODataType           = typename Problem::ODataType;
        using Vec                 = ext_vector_t<ODataType, kNormLaneN>;
        const volatile auto* slot = to_lds(reinterpret_cast<Vec*>(arena + Layout::kWeightOffset +
                                                                  team * Layout::kWeightBytes)) +
                                    (s * kNormSliceN + SliceColumn()) / kNormLaneN;
        const Vec v = *slot;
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
        ignore = arena;
        ignore = team;
        ignore = s;
        static_for<0, kNormLaneN, 1>{}([&](auto j) { columns(j) = 1.f; });
#endif
        return columns;
    }
    // A head a team: the norms read and write this wave's rows of Q's region as O's rows, a
    // slice of kNormSliceN columns at a time (a tile's worth of registers would not fit beside
    // o_acc).
    static constexpr index_t kNormSliceN = 16;
    // slices whose residual loads are in flight together (MegaSwapQO)
    static constexpr index_t kNormSliceBatch = 4;
    // The columns of a slice a lane holds: kNormLaneN of them in a row, from SliceColumn()
    // on (an O tile's lanes take a WMMA output block's 16 rows in turn, its two halves of
    // lanes the block's two halves of columns), in the order a row's elements are swept.
    static constexpr index_t kNormLaneN = kNormSliceN / 2;
    CK_TILE_DEVICE static index_t SliceColumn() { return (get_lane_id() >> 4) * kNormLaneN; }
    // values' kNormLaneN columns of this lane in slice s (values: a column each, of DataType),
    // as fp32
    template <typename DataType>
    CK_TILE_DEVICE static auto SliceColumns(const void* values, index_t s)
    {
        const DataType* const p =
            static_cast<const DataType*>(values) + s * kNormSliceN + SliceColumn();
        array<float, kNormLaneN> columns;
        static_for<0, kNormLaneN, 1>{}([&](auto j) { columns(j) = type_convert<float>(p[j]); });
        return columns;
    }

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
    // head (its weight: MegaSwapQO). The factor goes into a row's 1 / rms, not over the tile.
    template <typename OAccTile>
    CK_TILE_DEVICE static void
    MegaRmsNorm(OAccTile& o_acc, char* arena, index_t team, index_t event, float o_factor)
    {
        constexpr float kInvN  = 1.f / (kTeams * kN1);
        constexpr auto o_spans = OAccTile::get_distributed_spans();
        auto sum_sq            = RowSum(o_acc, [](auto x) { return x * x; });
        ExchangeRowSums(arena, team, event, sum_sq);
        const float eps = NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::rms_norm_eps);
        // a row's 1 / rms
        const float mean_factor = o_factor * o_factor * kInvN;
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
    // the row's every head, rounded to Q's type (the QK gemm and the Q residual read them).
    template <typename OAccTile, typename QLdsView>
    CK_TILE_DEVICE static void MegaLayerNorm(
        const OAccTile& o_acc, QLdsView& q_lds_view, char* arena, index_t team, index_t event)
    {
        constexpr float kInvN = 1.f / (kTeams * kN1);
        const auto f_sum      = [](auto e0, auto e1) { return e0 + e1; };
        // a row's sum and sum of squares, a slice at a time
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
        static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
            auto window = slice_window(s);
            auto q      = TileAsFloat(load_tile(window), true);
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
        ExchangeRowSums(arena, team, event, sum, sum_sq);
        const float eps = NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::layernorm_eps);
        // a row's 1 / std (sum_sq) and -mean / std (sum): Var(x) = E[x^2] - E[x]^2 (of a row
        // of nearly one value the difference rounds below 0: none is taken), and
        // (x - mean) / std a fused multiply-add an element
        tile_elementwise_inout(
            [&](auto& m, auto& r) {
                m *= kInvN;
                r = __builtin_amdgcn_rsqf(max(r * kInvN - m * m, 0.f) + eps);
                m *= -r;
            },
            sum,
            sum_sq);
        [[maybe_unused]] const void* const weight_ptr = [&]() -> const void* {
            if constexpr(Policy::kAffine)
                return NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::layernorm_weight);
            else
                return nullptr;
        }();
        [[maybe_unused]] const void* const bias_ptr = [&]() -> const void* {
            if constexpr(Policy::kAffine)
                return NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::layernorm_bias);
            else
                return nullptr;
        }();
        static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
            auto window                           = slice_window(s);
            auto q                                = TileAsFloat(load_tile(window), true);
            [[maybe_unused]] constexpr auto spans = decltype(q)::get_distributed_spans();
            // (the lane's columns of the slice: their weights and bias)
            [[maybe_unused]] array<float, kNormLaneN> weight, bias;
            if constexpr(Policy::kAffine)
            {
                static_for<0, kNormLaneN, 1>{}([&](auto j) {
                    weight(j) = 1.f;
                    bias(j)   = 0.f;
                });
                if(weight_ptr != nullptr)
                    weight = SliceColumns<QDataType>(weight_ptr, s);
                if(bias_ptr != nullptr)
                    bias = SliceColumns<QDataType>(bias_ptr, s);
            }
            const auto& scale = sum_sq.get_thread_buffer();
            const auto& shift = sum.get_thread_buffer();
            SweepRowPairs(q, [&](index_t i_row, FloatPair& pair) {
                pair = pair * scale[i_row] + shift[i_row];
            });
            if constexpr(Policy::kAffine)
            {
                sweep_tile_span(spans[I0], [&](auto idx0) {
                    index_t j = 0;
                    sweep_tile_span(spans[I1], [&](auto idx1) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        q(i_j_idx)             = q[i_j_idx] * weight[j] + bias[j];
                        ++j;
                    });
                });
            }
            store_tile(window, cast_tile<QDataType>(q));
        });
    }

    // A head a team: this wave's rows of Q's region hold the next tile's Q' (have_next) and take
    // the tile done (store_o: o_acc with its norm's weight, rounded to O's type, plus the
    // residual of its rows, row0 on of the workgroup's; staged for StoreOTile's copy), while
    // o_acc starts the next tile: at its Q residual (kQResidual: Q' / o_factor, o_factor what
    // O takes past its trips) or at 0. A slice at a time, each O slice written once its Q is
    // read.
    template <typename OAccTile, typename QLdsView>
    CK_TILE_DEVICE static void MegaSwapQO(OAccTile& o_acc,
                                          QLdsView& q_lds_view,
                                          char* arena,
                                          index_t team,
                                          float o_factor,
                                          index_t row0,
                                          bool store_o,
                                          bool have_next)
    {
        using ODataType = typename Problem::ODataType;
        static_assert(std::is_same_v<QDataType, ODataType>);
        // o_acc starts at Q' * start. Without the Q residual start is 0, one the compiler does
        // not know (ParkedZero): a tile starting at a literal 0, or at one value for every
        // element, has its first trip specialized, a second copy of the trip's code whose
        // registers the tile's end then lacks.
        const float start = [&]() {
            if constexpr(Policy::kQResidual)
                return 1.f / o_factor;
            else
            {
                ignore = o_factor;
                return ParkedZero(arena, team);
            }
        }();
        // (kAffine: the residual, read where the tile's end needs it)
        [[maybe_unused]] QrTdmGdpaRowNormArgs norm{};
        if constexpr(Policy::kAffine)
        {
            norm.residual        = NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::residual);
            norm.residual_stride = NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::residual_stride);
            norm.residual_rows   = NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::residual_rows);
        }
        [[maybe_unused]] const index_t rows_left = norm.residual_rows - row0;
        [[maybe_unused]] const bool add_residual = store_o && norm.residual != nullptr;
        // the residual's slice s of the tile, as O's rows (a tile inside the tensor loads
        // without the per-access bounds check)
        const auto load_residual = [&](auto s) {
            constexpr index_t n0 = s * kNormSliceN;
            const auto like =
                get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
            const auto r_view = make_naive_tensor_view<address_space_enum::global>(
                static_cast<const ODataType*>(norm.residual) +
                    static_cast<long_index_t>(row0) * norm.residual_stride,
                make_tuple(rows_left, number<kN1>{}),
                make_tuple(norm.residual_stride, number<1>{}),
                number<kNormLaneN>{},
                number<1>{});
            auto r_window = make_tile_window(r_view,
                                             make_tuple(number<kM0>{}, number<kNormSliceN>{}),
                                             {0, n0},
                                             like.get_tile_distribution());
            auto r        = make_static_distributed_tensor<ODataType>(like.get_tile_distribution());
            if(rows_left >= kM0)
                r = load_tile(r_window, number<-1>{}, bool_constant<false>{});
            else
                r = load_tile(r_window);
            return r;
        };
        const auto swap_slice = [&](auto s, [[maybe_unused]] const auto& r) {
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
                if constexpr(Policy::kAffine)
                {
                    {
                        // (the lane's columns of the slice: their parked weights)
                        const auto weight    = ParkedRmsWeights(arena, team, s);
                        constexpr auto spans = decltype(o_slice)::get_distributed_spans();
                        sweep_tile_span(spans[I0], [&](auto idx0) {
                            index_t j = 0;
                            sweep_tile_span(spans[I1], [&](auto idx1) {
                                o_slice(make_tuple(idx0, idx1)) *= weight[j];
                                ++j;
                            });
                        });
                    }
                    // O = round(round(O) + residual), as an add after the kernel
                    if constexpr(!std::is_null_pointer_v<std::decay_t<decltype(r)>>)
                    {
                        const auto r_f32 = TileAsFloat(r);
                        tile_elementwise_inout(
                            [](auto& o, const auto& e) {
                                o = type_convert<float>(type_convert<ODataType>(o)) + e;
                            },
                            o_slice,
                            r_f32);
                    }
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
        // kNormSliceBatch slices at a time: their residual loads are in flight together
        constexpr index_t kSlices = kN1 / kNormSliceN;
        static_assert(kSlices % kNormSliceBatch == 0);
        const auto swap_slices = [&](auto with_residual) {
            static_for<0, kSlices / kNormSliceBatch, 1>{}([&](auto g) {
                if constexpr(with_residual)
                {
                    const auto residual = generate_tuple(
                        [&](auto j) { return load_residual(number<g * kNormSliceBatch + j>{}); },
                        number<kNormSliceBatch>{});
                    static_for<0, kNormSliceBatch, 1>{}([&](auto j) {
                        swap_slice(number<g * kNormSliceBatch + j>{}, residual[j]);
                    });
                }
                else
                {
                    static_for<0, kNormSliceBatch, 1>{}(
                        [&](auto j) { swap_slice(number<g * kNormSliceBatch + j>{}, nullptr); });
                }
            });
        };
        // (a tile without a residual takes a path of its own: none of the residual's
        // registers set up, no branch a slice)
        if constexpr(Policy::kAffine)
        {
            if(add_residual)
                swap_slices(bool_constant<true>{});
            else
                swap_slices(bool_constant<false>{});
        }
        else
            swap_slices(bool_constant<false>{});
    }

    // Q kept: a key block's columns of the next tile's QK registers from its two slices of Q'
    // (c0, c1: this wave's rows of kNormSliceN columns each, as O's rows, of Q's type). A lane
    // holds a row's same columns in both: of a slice its half of them, of the QK registers'
    // block that half of each of the block's two slices, the first slice's ahead (the QK
    // gemm's A operand takes K as <halves of a block, halves of lanes, columns>). So the
    // registers are the two slices' in turn, as they are.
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

    // Q kept, a tile's trips and RMS norm done: O = round(round(o_acc * weight) + Q), each
    // slice over this wave's rows of the tile's Q (x: its region), staged there for
    // StoreOTile's copy. Without a residual, O = round(o_acc * weight).
    template <typename OAccTile>
    CK_TILE_DEVICE static void
    MegaStoreOverQ(const OAccTile& o_acc, QDataType* x, char* arena, index_t team)
    {
        using ODataType = typename Problem::ODataType;
        static_assert(std::is_same_v<QDataType, ODataType> && Policy::kAffine);
        auto view = make_tensor_view<address_space_enum::lds>(
            x, Policy::template MakeQLdsBlockDescriptor<Problem>());
        const auto store_slices = [&](auto with_residual) {
            static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
                constexpr index_t n0 = s * kNormSliceN;
                auto o_slice =
                    get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
                auto window          = make_tile_window(view,
                                               make_tuple(number<kM0>{}, number<kNormSliceN>{}),
                                                        {0, n0},
                                               o_slice.get_tile_distribution());
                const auto weight    = ParkedRmsWeights(arena, team, s);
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
                    const auto r = TileAsFloat(load_tile(window));
                    tile_elementwise_inout(
                        [](auto& o, const auto& e) {
                            o = type_convert<float>(type_convert<ODataType>(o)) + e;
                        },
                        o_slice,
                        r);
                }
                store_tile(window, cast_tile<QDataType>(o_slice));
            });
        };
        // (a call without a residual takes these instances too, for their end of a tile: a
        // path of its own)
        if(NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::residual) != nullptr)
            store_slices(bool_constant<true>{});
        else
            store_slices(bool_constant<false>{});
        s_wait_dscnt<0>();
    }

    // Q kept, the next tile's Q landed in x and o_acc free: o_acc takes this wave's rows of Q,
    // the layer norm over the row's every head (kLayerNorm; in registers, Q stays as it is in
    // LDS), and starts the tile at Q' * start (see MegaSwapQO); q_tile, the QK gemm's
    // registers, is Q' too.
    template <typename OAccTile, typename QTile>
    CK_TILE_DEVICE static void MegaBeginOverQ(
        OAccTile& o_acc, QTile& q_tile, QDataType* x, char* arena, index_t team, float o_factor)
    {
        const float start = [&]() {
            if constexpr(Policy::kQResidual)
                return 1.f / o_factor;
            else
            {
                ignore = o_factor;
                return ParkedZero(arena, team);
            }
        }();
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
        if constexpr(!Policy::kLayerNorm)
        {
            // Q' is Q, as it is read
            static_for<0, kN1 / kK0, 1>{}([&](auto b) {
                const auto take_slice = [&](auto s) {
                    auto window  = slice_window(s);
                    const auto c = load_tile(window);
                    auto q       = TileAsFloat(c);
                    tile_elementwise_inout([&](auto& e) { e *= start; }, q);
                    set_slice(s, q);
                    return c;
                };
                const auto c0 = take_slice(number<b * kBlockSlices>{});
                const auto c1 = take_slice(number<b * kBlockSlices + 1>{});
                set_q_block(b, c0, c1);
            });
            s_wait_dscnt<0>();
            return;
        }
        constexpr float kInvN = 1.f / (kTeams * kN1);
        const auto f_sum      = [](auto e0, auto e1) { return e0 + e1; };
        static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
            auto window = slice_window(s);
            set_slice(s, TileAsFloat(load_tile(window), true));
        });
        // a row's sum and sum of squares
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
        ExchangeRowSums(arena, team, 0, sum, sum_sq);
        const float eps = NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::layernorm_eps);
        // (Var(x) = E[x^2] - E[x]^2, not below 0: see MegaLayerNorm)
        tile_elementwise_inout(
            [&](auto& m, auto& r) {
                m *= kInvN;
                r = __builtin_amdgcn_rsqf(max(r * kInvN - m * m, 0.f) + eps);
                m *= -r;
            },
            sum,
            sum_sq);
        const auto& scale = sum_sq.get_thread_buffer();
        const auto& shift = sum.get_thread_buffer();
        SweepRowPairs(o_acc, [&](index_t i_row, FloatPair& pair) {
            pair = pair * scale[i_row] + shift[i_row];
        });
        const void* const weight_ptr =
            NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::layernorm_weight);
        const void* const bias_ptr = NormArgOf(arena, team, &QrTdmGdpaRowNormArgs::layernorm_bias);
        // (the lane's columns of a slice: their weights and bias)
        if(weight_ptr != nullptr || bias_ptr != nullptr)
        {
            static_for<0, kN1 / kNormSliceN, 1>{}([&](auto s) {
                constexpr index_t n0 = s * kNormSliceN;
                auto o_slice =
                    get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{});
                array<float, kNormLaneN> weight, bias;
                static_for<0, kNormLaneN, 1>{}([&](auto j) {
                    weight(j) = 1.f;
                    bias(j)   = 0.f;
                });
                if(weight_ptr != nullptr)
                    weight = SliceColumns<QDataType>(weight_ptr, s);
                if(bias_ptr != nullptr)
                    bias = SliceColumns<QDataType>(bias_ptr, s);
                constexpr auto spans = decltype(o_slice)::get_distributed_spans();
                sweep_tile_span(spans[I0], [&](auto idx0) {
                    index_t j = 0;
                    sweep_tile_span(spans[I1], [&](auto idx1) {
                        constexpr auto i_j_idx = make_tuple(idx0, idx1);
                        o_slice(i_j_idx)       = o_slice[i_j_idx] * weight[j] + bias[j];
                        ++j;
                    });
                });
                set_slice(s, o_slice);
            });
        }
        // Q' rounded to Q's type: the QK registers a key block, o_acc its slices
        static_for<0, kN1 / kK0, 1>{}([&](auto b) {
            const auto round_slice = [&](auto s) {
                constexpr index_t n0 = s * kNormSliceN;
                const auto rounded   = cast_tile<QDataType>(
                    get_slice_tile(o_acc, sequence<0, n0>{}, sequence<kM0, n0 + kNormSliceN>{}));
                auto q = TileAsFloat(rounded);
                tile_elementwise_inout([&](auto& e) { e *= start; }, q);
                set_slice(s, q);
                return rounded;
            };
            const auto c0 = round_slice(number<b * kBlockSlices>{});
            const auto c1 = round_slice(number<b * kBlockSlices + 1>{});
            set_q_block(b, c0, c1);
        });
    }

    // The workgroup's query tiles, one trip per (query tile, key tile) pair: a trip's head (a
    // barrier, every wave done with the last trip's buffers) waits for the transfers issued
    // before the last head (its V and K, and the next trip's K: its first slice is read under
    // this trip's PV gemm and the next QK starts on registers) and issues V two trips ahead and
    // K three (three V and four K buffers, rotating), then, kQIssueAhead trips before a query
    // tile's last, the next Q. Waiting for every transfer instead (V and K a trip ahead and two)
    // GDPA took 2.2% longer at 256 keys.
    // store_o(o_acc, i_tile, o_lds) stores query tile i_tile (of this workgroup) from o_acc
    // through o_lds, Q's region: the next Q is read into registers first, and the copy is
    // waited for before that region takes the Q after it.
    template <typename QDramBlockWindowTmp,
              typename KDramBlockWindowTmp,
              typename VDramBlockWindowTmp,
              typename StoreO>
    CK_TILE_DEVICE void RunQTiles(const QDramBlockWindowTmp& q_dram_block_window_tmp,
                                  const KDramBlockWindowTmp& k_dram_block_window_tmp,
                                  const VDramBlockWindowTmp& v_dram_block_window_tmp,
                                  FmhaMask mask,
                                  index_t num_block_q_tiles,
                                  index_t seqlen_k,
                                  float scale_s,
                                  void* smem_arena,
                                  StoreO&& store_o,
                                  [[maybe_unused]] const QrTdmGdpaRowNormArgs& norm = {}) const
    {
        using Layout = typename Policy::template LdsArenaLayout<Problem>;

        constexpr auto gemm_0 = Policy::template GetQKBlockGemm<Problem>();
        constexpr auto gemm_1 = Policy::template GetPVBlockGemm<Problem>();
        using Gemm0T          = remove_cvref_t<decltype(gemm_0)>;
        using Gemm1T          = remove_cvref_t<decltype(gemm_1)>;

        auto s_acc = gemm_0.MakeCBlockTile();
        auto o_acc = gemm_1.MakeCBlockTile();

        const TDMConfig tdm_config_q =
            detail::make_tdm_config<typename Policy::template LdsPaddingConfigQ<Problem>>();
        const TDMConfig tdm_config_k =
            detail::make_tdm_config<typename Policy::template LdsPaddingConfigK<Problem>>();
        const TDMConfig tdm_config_v =
            detail::make_tdm_config<typename Policy::template LdsPaddingConfigV<Problem>>();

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
                             PingPong::VSeqOffset(0),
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
                             PingPong::VReadLengths(),
                             {0, 0},
                             Policy::template MakeVRegTileDistribution<Problem>());

        // (A head a team with its keys staged: a team has kKSlots slots, what the dispatch's
        // max_seqlen_k bounds. A batch with more keys than its caller said keeps to them, its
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
        const index_t num_total    = nk * num_q_tiles;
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
        // A head a team whose key tiles stream through its slots (kStreamKV): they stay as they
        // are, the activation takes scale_s and O its factor.
        constexpr bool stream = [] {
            if constexpr(kHeadTeams)
                return Policy::kStreamKV;
            else
                return false;
        }();
        constexpr bool prescaled = kPrescaleKV && !stream;
        // ... and whose tiles keep their Q for O's residual (kQKept)
        constexpr bool kept = detail::qr_tdm_gdpa_q_kept<Policy>::value;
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

        // K / V of the next key tile into a buffer: the key tiles in order, round and round (the
        // windows walk them and go back to the first after the last). Past the last trip they go
        // on into free buffers, unread: a branch at every trip head cost more than these few
        // tiles. Each is one TDM instruction per wave (a window has one coordinate).
        index_t k_tile_next = 0;
        index_t v_tile_next = 0;
        const auto issue_k  = [&](KDataType* buf) {
            k_lds_write_window.set_bottom_tensor_view_data_ptr(buf);
            load_tile_tdm(tdm_config_k, k_lds_write_window, k_dram_window);
            const bool wrap = ++k_tile_next == nk;
            move_tile_window(k_dram_window, {wrap ? -(nk - 1) * kN0 : kN0, 0});
            k_tile_next = wrap ? 0 : k_tile_next;
        };
        const auto issue_v = [&](VDataType* buf) {
            v_lds_write_window.set_bottom_tensor_view_data_ptr(buf);
            load_tile_tdm(tdm_config_v, v_lds_write_window, v_dram_window);
            const bool wrap = ++v_tile_next == nk;
            move_tile_window(v_dram_window, PingPong::VSeqOffset(wrap ? -(nk - 1) * kN0 : kN0));
            v_tile_next = wrap ? 0 : v_tile_next;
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
                    load_tile_tdm(tdm_config_q, q_band_lds, q_band_window);
                    move_tile_window(q_band_window, {kQBand, 0});
                });
            }
            else
            {
                load_tile_tdm(tdm_config_q, q_lds_store_window, q_dram_window);
                move_tile_window(q_dram_window, {kM0, 0});
            }
        };

        // A trip: S = Q K_i^T, P = act(S), O += P V_i, the next trip's first K slice read under
        // the PV gemm. Resident: then on to the next staged key tile, the first after the last.
        auto q_tile = decltype(load_tile(q_lds_read_window)){};
        index_t i_k = 0; // key tile of this trip

        // (prefetch: the trip reads the next trip's first K slice under its PV gemm. A head a
        // team keeps no K slice across a tile's end, where the registers are short: it reads
        // a tile's first one before the tile's trips.)
        const auto trip = [&](bool prefetch = true) {
            // S = Q K^T: the first slice already in registers
            clear_tile(s_acc);
            static_for<0, k0_loops, 1>{}([&](auto i_k0) {
                if constexpr(i_k0 + 1 < k0_loops)
                {
                    k_tiles(number<i_k0 + 1>{}) = load_tile(k_lds_read_window);
                    if constexpr(i_k0 + 2 < k0_loops)
                        move_tile_window(k_lds_read_window, {0, kK0});
                }
                gemm_0(s_acc,
                       get_slice_tile(
                           q_tile, sequence<0, i_k0 * kK0>{}, sequence<kM0, (i_k0 + 1) * kK0>{}),
                       k_tiles[i_k0]);
            });
            PingPong::template SchedReadsAheadOfWmma<Gemm0T::MIterPerWarp,
                                                     Gemm0T::MIterPerWarp * Gemm0T::NIterPerWarp *
                                                         k0_loops,
                                                     kQkReadAheadWmma>();
            move_tile_window(k_lds_read_window, {0, -kK0 * (k0_loops - 1)});

            const index_t k_start = i_k * kN0;
            if(mask.IsEdgeTile(q_origin.at(I0), k_start, number<kM0>{}, number<kN0>{}))
            {
                set_tile_if(
                    s_acc, type_convert<SaccDataType>(Base::kMaskedScore), [&](auto tile_idx) {
                        return mask.IsOutOfBound(q_origin.at(I0) + tile_idx.at(I0),
                                                 k_start + tile_idx.at(I1));
                    });
            }

            // P = act(scale_s S), without its constant factor where O takes it
            auto p_compute =
                make_static_distributed_tensor<SMPLComputeDataType>(s_acc.get_tile_distribution());
            if constexpr(kPrescaleKV && kHeadTeams)
            {
                if(prescaled)
                    attention_activation_prescaled_x2<Base::Activation>(
                        s_acc.get_thread_buffer(), p_compute.get_thread_buffer());
                else
                    attention_activation_x2<Base::Activation, kActFactorOnO>(
                        s_acc.get_thread_buffer(), p_compute.get_thread_buffer(), scale_s);
            }
            else if constexpr(kPrescaleKV)
                attention_activation_prescaled_x2<Base::Activation>(s_acc.get_thread_buffer(),
                                                                    p_compute.get_thread_buffer());
            else
                attention_activation_x2<Base::Activation, kActFactorOnO>(
                    s_acc.get_thread_buffer(), p_compute.get_thread_buffer(), scale_s);
            auto p_tile = Base::template RepackPForGemm1<remove_cvref_t<decltype(gemm_1)>>(
                cast_tile<typename Base::PDataType>(p_compute));

            // the next trip's first K slice, under this trip's PV gemm (past the last trip:
            // a landed tile, unused)
            if(prefetch)
                prefetch_k(k_buf1);

            // O += P V_i
            v_lds_read_window.set_bottom_tensor_view_data_ptr(v_buf0);
            auto v_tile = PingPong::LoadVTile(v_lds_read_window);
            static_for<0, k1_loops, 1>{}([&](auto i_k1) {
                auto p_slice = get_slice_tile(
                    p_tile, sequence<0, i_k1 * kK1>{}, sequence<kM0, (i_k1 + 1) * kK1>{});
                if constexpr(i_k1 + 1 < k1_loops)
                {
                    gemm_1(o_acc, p_slice, v_tile);
                    move_tile_window(v_lds_read_window, PingPong::VSeqOffset(kK1));
                    v_tile = PingPong::LoadVTile(v_lds_read_window);
                }
                else
                    gemm_1(o_acc, p_slice, v_tile);
            });
            move_tile_window(v_lds_read_window, PingPong::VSeqOffset(-kK1 * (k1_loops - 1)));
            PingPong::template SchedReadsAheadOfWmma<Gemm1T::MIterPerWarp,
                                                     Gemm1T::MIterPerWarp * Gemm1T::NIterPerWarp *
                                                         k1_loops,
                                                     kPvReadAheadWmma>();
            if constexpr(kResident)
            {
                // (streaming: the caller rotates its buffers)
                if constexpr(!stream)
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
        // and round) and, once they landed and every wave is past a barrier, scales them in place
        // (its waves a tile's rows, the lanes a row's columns: kPrescaleKV). A head a team:
        // each team its head's.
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
                    scale_tiles(k_lds_view,
                                k_res,
                                kResStrides[0],
                                attention_activation_prescale<Base::Activation>(scale_s),
                                number<kSubQKHeaddim>{});
                    scale_tiles(v_lds_view,
                                v_res,
                                kResStrides[1],
                                attention_activation_prescaled_out_factor<Base::Activation>(),
                                number<kN1>{});
                }
            }
            else
                ignore = tiles;
        };
        // the staged tiles the trips walk
        const auto walk_tiles = [&](index_t tiles) {
            k_res_end = k_res + tiles * kResStrides[0];
            v_res_end = v_res + tiles * kResStrides[1];
            k_buf0    = reinterpret_cast<KDataType*>(k_res);
            k_buf1    = reinterpret_cast<KDataType*>(tiles > 1 ? k_res + kResStrides[0] : k_res);
            v_buf0    = reinterpret_cast<VDataType*>(v_res);
        };

        if constexpr(kHeadTeams)
        {
            // A head a team: every team walks the workgroup's query tiles, on its head, and
            // between two tiles the teams normalize the rows over their heads. Up to kKSlots
            // key tiles are staged once for the workgroup: a trip issues and waits for
            // nothing, the next Q is issued kQIssueAhead trips before a tile's last (the last O
            // copy out of its rows done by then) and the tile done is staged over it as o_acc
            // takes it (MegaSwapQO).
            static_assert(sizeof(QDataType) == sizeof(typename Problem::ODataType) &&
                              kSubQKHeaddim == kN1,
                          "O is staged over the Q rows");
            ParkNormArgs(arena, team, norm);
            if constexpr(Policy::kAffine)
                ParkRmsWeights(arena, team, norm.rms_norm_weight);
            // what O takes past a tile's trips (a Q residual starts o_acc without it)
            const float o_factor = [&]() {
                if constexpr(kActFactorOnO)
                    return prescaled ? 1.f
                                     : attention_activation_out_factor<Base::Activation>(scale_s);
                else
                    return 1.f;
            }();
            // a tile done: staged over its Q rows (MegaSwapQO), copied out
            const auto store_tile_o = [&](index_t i_q, bool next) {
                MegaSwapQO(o_acc, q_lds_view, arena, team, o_factor, i_q * kM0, true, next);
                store_o(o_acc, i_q + first_q_tile, static_cast<void*>(o_stage), true);
            };
            // the next tile's Q' (its rows landed): the layer norm, the QK gemm's registers
            // (the norms take the two buffers of row sums in turn: ExchangeRowSums)
            const auto begin_tile = [&]() {
                if constexpr(Policy::kLayerNorm)
                    MegaLayerNorm(o_acc, q_lds_view, arena, team, 0);
                q_tile = load_tile(q_lds_read_window);
                s_wait_dscnt<0>();
            };
            // the tile done: the RMS norm (O's factor with it)
            // (The exchanges take the two buffers of row sums in turn: with a layer norm
            // that is the next tile's, in buffer 0; without one, the tiles' RMS norms
            // alternate.)
            const auto end_tile = [&](index_t i_q) {
                MegaRmsNorm(o_acc, arena, team, Policy::kLayerNorm ? 1 : (i_q & 1), o_factor);
            };
            if constexpr(!stream)
            {
                stage_tiles(nk);
                issue_q();
                s_wait_tensorcnt_barrier<0>();
                if(prescaled)
                {
                    prescale_tiles(nk);
                    block_sync_lds<0>();
                }
                begin_tile();
                MegaSwapQO(o_acc, q_lds_view, arena, team, o_factor, 0, false, true);
                for(index_t i_q = 0; i_q < num_q_tiles; ++i_q)
                {
                    const bool next = i_q + 1 < num_q_tiles;
                    // (the tile's first K slice)
                    if(nk > 0)
                        prefetch_k(k_buf0);
                    // (a pass even without keys: the next Q's issue)
                    i_k = 0;
                    do
                    {
                        if(i_k == q_issue_trip && next)
                        {
                            // Q's region takes the next Q: the last O copy out of it done
                            s_wait_asynccnt<0>();
                            issue_q();
                        }
                        if(i_k < nk)
                            trip(i_k + 1 < nk);
                    } while(++i_k < nk);
                    end_tile(i_q);
                    if(next)
                    {
                        s_wait_tensorcnt<0>(); // this wave's next Q rows
                        begin_tile();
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
                if constexpr(kept)
                {
                    // Q kept: a team's Q regions take its tiles in turn. A tile's Q stays in
                    // its region through its trips, where its O then takes it as the residual
                    // and is staged (MegaStoreOverQ); copied out, the region takes the Q after
                    // the next. The key tiles stream through two K and two V buffers: a trip's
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
                    issue_v(v_slot(0));
                    issue_k(k_slot(0));
                    s_wait_tensorcnt_barrier<0>();
                    MegaBeginOverQ(o_acc, q_tile, x_region(0), arena, team, o_factor);
                    for(index_t i_q = 0; i_q < num_q_tiles; ++i_q)
                    {
                        const bool next = i_q + 1 < num_q_tiles;
                        // (a pass even without keys: the next Q's issue)
                        i_k = 0;
                        do
                        {
                            const bool run = i_k < nk;
                            if(run)
                            {
                                s_wait_tensorcnt<0>();
                                block_sync_lds<0>();
                                issue_v(v_slot(1));
                                issue_k(k_slot(1));
                                prefetch_k(k_slot(0));
                            }
                            if(i_k == q_issue_trip && next)
                            {
                                // the region of the tile before this: its O copy done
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
                        } while(++i_k < nk);
                        end_tile(i_q);
                        MegaStoreOverQ(o_acc, x_region(i_q), arena, team);
                        store_o(o_acc, i_q + first_q_tile, static_cast<void*>(x_region(i_q)), true);
                        if(next)
                        {
                            s_wait_tensorcnt<0>(); // this wave's next Q rows
                            MegaBeginOverQ(o_acc, q_tile, x_region(i_q + 1), arena, team, o_factor);
                        }
                    }
                    s_wait_tensorcnt<0>();
                    s_wait_asynccnt<0>();
                    return;
                }
                // More key tiles than a team keeps staged: its slots are four K and three V
                // buffers, and the key tiles stream through them as in the q-loop below (a trip's
                // head, a barrier, waits for the transfers issued before the last head and issues
                // V two trips ahead and K three), round and round over the query tiles.
                // The buffers rotate by two counters (the first of this trip's K and V slots),
                // not as pointers: the fewer scalars the loop carries the better.
                static_assert(Layout::kKSlots >= 4, "four K and three V buffers");
                index_t k_first = 0, v_first = 0;
                const auto k_slot = [&](index_t ahead) {
                    return reinterpret_cast<KDataType*>(arena + team * Layout::kHeadStride +
                                                        Layout::kKResOffset +
                                                        ((k_first + ahead) & 3) * Layout::kKStride);
                };
                const auto v_slot = [&](index_t ahead) {
                    const index_t slot = v_first + ahead;
                    return reinterpret_cast<VDataType*>(
                        arena + team * Layout::kHeadStride + Layout::kVResOffset +
                        (slot < 3 ? slot : slot - 3) * Layout::kVStride);
                };
                issue_q();
                issue_v(v_slot(0));
                issue_v(v_slot(1));
                issue_k(k_slot(0));
                issue_k(k_slot(1));
                issue_k(k_slot(2));
                s_wait_tensorcnt_barrier<0>();
                begin_tile();
                MegaSwapQO(o_acc, q_lds_view, arena, team, o_factor, 0, false, true);
                for(index_t i_q = 0; i_q < num_q_tiles; ++i_q)
                {
                    const bool next = i_q + 1 < num_q_tiles;
                    // (the tile's first K slice: its tile landed by the last head)
                    if(nk > 0)
                        prefetch_k(k_slot(0));
                    // (a pass even without keys: the next Q's issue)
                    i_k = 0;
                    do
                    {
                        const bool run = i_k < nk;
                        if(run)
                        {
                            // this trip's V and K and the next trip's K landed (the transfers
                            // of the last head, and a Q issued after them, may be in flight);
                            // every wave is done with the last trip's buffers
                            s_wait_tensorcnt<2>();
                            block_sync_lds<0>();
                            issue_v(v_slot(2));
                            issue_k(k_slot(3));
                        }
                        if(i_k == q_issue_trip && next)
                        {
                            s_wait_asynccnt<0>();
                            issue_q();
                        }
                        if(run)
                        {
                            k_buf0 = k_slot(0);
                            k_buf1 = k_slot(1);
                            v_buf0 = v_slot(0);
                            trip(i_k + 1 < nk);
                            k_first = (k_first + 1) & 3;
                            v_first = v_first == 2 ? 0 : v_first + 1;
                        }
                    } while(++i_k < nk);
                    end_tile(i_q);
                    if(next)
                    {
                        s_wait_tensorcnt<0>(); // this wave's next Q rows
                        begin_tile();
                        store_tile_o(i_q, true);
                    }
                    else
                        store_tile_o(i_q, false);
                }
                s_wait_tensorcnt<0>();
                s_wait_asynccnt<0>();
                return;
            }
        }

        if constexpr(kResident)
        {
            static_assert(sizeof(QDataType) == sizeof(typename Problem::ODataType) &&
                              kSubQKHeaddim == kN1,
                          "O is staged over the Q rows");
            if(nk > Layout::kKSlots)
            {
                // More key tiles than the LDS holds: a query tile takes them a chunk of kKSlots at
                // a time, each staged for every team at once. The teams stay in step (three
                // barriers a chunk: every wave done with the last chunk, the chunk landed, the
                // chunk scaled), a team past its last query tile only keeping the barriers.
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
                                q_tile = load_tile(q_lds_read_window);
                            walk_tiles(tiles);
                            // (the last trip read the first slice of a tile since restaged, and
                            // left the read window a slice on)
                            if constexpr(k0_loops > 1)
                            {
                                if(k_slice_read)
                                    move_tile_window(k_lds_read_window, {0, -kK0});
                            }
                            k_slice_read = true;
                            prefetch_k(k_buf0);
                            for(index_t t = 0; t < tiles; ++t)
                            {
                                i_k = t0 + t;
                                trip();
                            }
                        }
                    }
                    if(mine)
                    {
                        if constexpr(kActFactorOnO && !kPrescaleKV)
                        {
                            const float f =
                                attention_activation_out_factor<Base::Activation>(scale_s);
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
            stage_tiles(nk);
            if(num_q_tiles > 0)
                issue_q();
            s_wait_tensorcnt_barrier<0>();
            if constexpr(kPrescaleKV)
            {
                prescale_tiles(nk);
                block_sync_lds<0>();
            }
            if(num_q_tiles <= 0)
                return;
        }
        else
        {
            // prologue: Q_0, V of the first two trips, K of the first three; every transfer
            // landed
            issue_q();
            issue_v(v_buf0);
            issue_v(v_buf1);
            issue_k(k_buf0);
            issue_k(k_buf1);
            issue_k(k_buf2);
            s_wait_tensorcnt_barrier<0>();
        }
        q_tile = load_tile(q_lds_read_window);
        // (resident: read, before a trip issues the next Q over these rows)
        if constexpr(kResident)
            s_wait_dscnt<0>();
        prefetch_k(k_buf0);

        clear_tile(o_acc);
        index_t i_q     = 0; // query tile of this trip
        index_t i_total = 0;
        do
        {
            if constexpr(!kResident)
            {
                // every transfer but the last head's V and K landed (they retire in issue
                // order; a Q issued after them is waited for with its V): this trip's V and K
                // and the next trip's K; every wave is done with the last trip's buffers, which
                // take V two trips ahead and K three
                s_wait_tensorcnt<2>();
                // (the trip that issues the next Q: every wave's O copy out of Q's region is
                // done by the barrier, not this wave's alone, since the rows a wave stages O
                // in are not the rows its Q transfer writes)
                if(i_k == q_issue_trip)
                    s_wait_asynccnt<0>();
                block_sync_lds<0>();
                issue_v(v_buf2);
                issue_k(k_buf3);
            }
            if(i_k == q_issue_trip)
            {
                // Q's region takes the next Q: the last O copy out of it done
                s_wait_asynccnt<0>();
                if(i_q + 1 < num_q_tiles)
                    issue_q();
            }

            trip();

            if(i_k + 1 == nk)
            {
                if(i_q + 1 < num_q_tiles)
                {
                    if constexpr(kResident)
                    {
                        // the next Q into registers: the wave's own rows, which then take its O
                        s_wait_tensorcnt<0>();
                        q_tile = load_tile(q_lds_read_window);
                        s_wait_dscnt<0>();
                    }
                    else
                    {
                        // the next Q into registers: a head has waited for it two heads after
                        // its issue, else it is waited for here
                        if(i_k < q_issue_trip + 2)
                            s_wait_tensorcnt_barrier<0>();
                        q_tile = load_tile(q_lds_read_window);
                        block_sync_lds<0>(); // every wave read Q: its region takes the O shuffle
                    }
                }
                if constexpr(kActFactorOnO && !kPrescaleKV)
                {
                    const float f = attention_activation_out_factor<Base::Activation>(scale_s);
                    tile_elementwise_inout([&](auto& o) { o *= f; }, o_acc);
                }
                store_o_tile(o_acc, i_q);
                clear_tile(o_acc);
                ++i_q;
            }
            i_k = i_k + 1 == nk ? 0 : i_k + 1;
            if constexpr(!kResident)
            {
                // the buffers move down a trip, this trip's becoming the free ones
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
        } while(++i_total < num_total);

        // the transfers past the last trip, before the workgroup's LDS goes to another
        s_wait_tensorcnt<0>();
        s_wait_asynccnt<0>();
    }
};

} // namespace ck_tile
