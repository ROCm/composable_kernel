// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/common/tensor_layout.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_scheduler.hpp"
#include "ck_tile/ops/gemm/pipeline/gemm_pipeline_problem.hpp"
#include "ck_tile/ops/gemm/pipeline/tile_gemm_traits.hpp"

namespace ck_tile {

/**
 * @brief The GEMM traits of an MX TDM GEMM pipeline instance (comp_tdm_scheduled, comp_tdm_ring):
 * TdmGemmTraits over RCR TileGemmUniversalTraits, with the code paths that depend on the
 * problem's M, N and K.
 *
 * EdgeM / EdgeN (kPadM / kPadN): the last M (N) tile is partial, its TDM rows clipped and its D
 * vectors masked. WideA / WideB: A's or B's offsets pass 2^31, and the pipeline rebases their
 * tiles' views at an i64 row offset. They are not LargeTensors: the kernel's views stay i32. E's
 * offsets past 2^31 are the epilogue's (MxTdmStoreEpilogue's RebaseE), which the kernel checks
 * (MxGemmKernel::GetUnsupportedReason). TailSteps: the K steps of a last, partial tile of
 * fewer K steps than a whole one, run after the loop (0 without one); a partial tile of every K
 * step (K mod tile_k above tile_k - 128) runs in the loop as a whole tile, zero-filled past K.
 * The edge and wide paths are supersets of the ones they replace (an edge kernel runs whole tiles,
 * a wide one narrow offsets), so one instance serves every problem its traits cover; TailSteps
 * must be the problem's. In comp_tdm_scheduled the loop's tile count modulo the LDS buffer count
 * (its parity with 2 buffers) is the TailNumber, chosen at run time; comp_tdm_ring's loop has one
 * variant. MxTdmSelectTraits gives the values an M x N x K problem needs. A pipeline may take a
 * subset: comp_tdm_ring has no edges and reads TailSteps as a flag (MxTdmRingGemmTraits).
 */
template <bool EdgeM_        = false,
          bool EdgeN_        = false,
          bool WideA_        = false,
          bool WideB_        = false,
          index_t TailSteps_ = 0>
struct MxTdmGemmTraits : TdmGemmTraits<TileGemmUniversalTraits<EdgeM_,
                                                               EdgeN_,
                                                               false,
                                                               true,
                                                               tensor_layout::gemm::RowMajor,
                                                               tensor_layout::gemm::ColumnMajor,
                                                               tensor_layout::gemm::RowMajor,
                                                               false,
                                                               false,
                                                               false,
                                                               1,
                                                               false,
                                                               16,
                                                               DataCachePrefetchKind::None,
                                                               DataCachePrefetchKind::None,
                                                               false,
                                                               false>,
                                       WideA_,
                                       WideB_>
{
    static constexpr bool kEdgeM        = EdgeM_;
    static constexpr bool kEdgeN        = EdgeN_;
    static constexpr index_t kTailSteps = TailSteps_;
    static constexpr bool kHasTail      = TailSteps_ != 0;
};

/// The MxTdmGemmTraits values of one M x N x K problem, as host values, and wide_e: whether its
/// E needs an epilogue that rebases E (MxTdmStoreEpilogue's RebaseE).
struct MxTdmShapeTraits
{
    bool edge_m;
    bool edge_n;
    bool wide_a;
    bool wide_b;
    bool wide_e;
    index_t tail_steps;
};

/// The code and message of the kernel's check of E (MxGemmKernel::GetUnsupportedReason), which
/// follows the pipeline's: E's element offsets pass 2^31 (MxTdmProblemSpans::wide_e) and the
/// epilogue does not rebase E's view per tile.
inline constexpr const char* kMxTdmWideEReasonCode = "wide_e";
inline constexpr const char* kMxTdmWideEReasonMessage =
    "E's offsets pass 2^31: needs an epilogue that rebases E (MxTdmStoreEpilogue's RebaseE)";

namespace mx_tdm {

/// Bits per K value of an A or B type, whose sizeof(T) bytes hold numeric_traits<T>::PackedSize
/// values: 4 for pk_fp4_t, 6 for pk_fp6x16_t, 8 for fp8_t and bf8_t. Wider types count as 8: the
/// pipelines take only the 4-, 6- and 8-bit MX types (their GetReason rejects the others), and 8
/// keeps the byte math of such a rejected instance defined.
template <typename T>
CK_TILE_HOST_DEVICE constexpr index_t elem_bits()
{
    constexpr index_t packed = numeric_traits<remove_cvref_t<T>>::PackedSize;
    // Protects k_bytes and the row strides (sizeof(T) / PackedSize bytes per K value): sizeof(T)
    // must hold PackedSize values of a whole number of bits. They then agree for every type of at
    // most 8 bits; GetReason's Dtype rule rejects the wider ones, which count as 8 here.
    static_assert(sizeof(T) * 8 % packed == 0,
                  "MX TDM GEMM: sizeof(T) * 8 must be a multiple of PackedSize");
    constexpr index_t bits = static_cast<index_t>(sizeof(T) * 8) / packed;
    return bits < 8 ? bits : 8;
}

/// Bytes of k K values of an A or B row of T, for k >= 0 (a multiple of 4 with 6-bit types, which
/// take 3 bytes per 4 values). The policies' GetKBytes (in index_t, which divides by a power of
/// two with a shift) and MxTdmSpans (in long_index_t) both count K bytes with it.
template <typename T, typename Int>
CK_TILE_HOST_DEVICE constexpr Int k_bytes(Int k)
{
    constexpr index_t bits = elem_bits<T>();
    if constexpr(std::is_same_v<Int, index_t>)
    {
        if constexpr(bits == 6)
            return integer_divide_nonnegative<4>(k) * 3;
        else
            return integer_divide_nonnegative<8 / bits>(k);
    }
    else
        return bits == 6 ? k / 4 * 3 : k / (8 / bits);
}

} // namespace mx_tdm

/**
 * @brief The extents of an M x N x K problem that bound the offsets of an MX TDM GEMM instance, in
 *        64-bit arithmetic: M and N rounded up to whole tiles (a partial last tile's rows reach the
 *        next whole tile), the bytes of an A or B row and the K steps of the K-major scales
 *        ([ceil(K / 128)][M or N][4]). MxTdmSpans gives them for an instance's tile and types.
 */
struct MxTdmProblemSpans
{
    long_index_t span_m;
    long_index_t span_n;
    long_index_t packed_k;
    long_index_t k_steps;

    static constexpr long_index_t kSpan = 1ll << 31;

    /// A's byte offsets pass 2^31 (WideA).
    CK_TILE_HOST_DEVICE constexpr bool wide_a() const { return span_m * packed_k > kSpan; }
    /// B's byte offsets pass 2^31 (WideB).
    CK_TILE_HOST_DEVICE constexpr bool wide_b() const { return span_n * packed_k > kSpan; }
    /// E's element offsets pass 2^31 (an epilogue that rebases E).
    CK_TILE_HOST_DEVICE constexpr bool wide_e() const { return span_m * span_n > kSpan; }
    /// The K-major scales of A or B pass 2^31 bytes; their offsets stay 32-bit.
    CK_TILE_HOST_DEVICE constexpr bool scale_span() const
    {
        return (span_m > span_n ? span_m : span_n) * k_steps * 4 > kSpan;
    }
};

/// The MxTdmProblemSpans of an M x N x K problem on an instance of Problem's tile and types.
template <typename Problem>
CK_TILE_HOST_DEVICE constexpr MxTdmProblemSpans
MxTdmSpans(long_index_t M, long_index_t N, long_index_t K)
{
    using Shape = typename Problem::BlockGemmShape;
    // The scales hold one word per 128 K values.
    return {integer_least_multiple(M, Shape::kM),
            integer_least_multiple(N, Shape::kN),
            mx_tdm::k_bytes<remove_cvref_t<typename Problem::ADataType>>(K),
            integer_divide_ceil(K, long_index_t{128})};
}

/// Whether Problem's cluster (kclusterN N tiles by kclusterM M tiles) divides the grid of an
/// M x N problem's tiles, a partial last tile counted.
template <typename Problem>
CK_TILE_HOST_DEVICE constexpr bool MxTdmClusterDividesGrid(long_index_t M, long_index_t N)
{
    using Shape = typename Problem::BlockGemmShape;
    return integer_divide_ceil(N, long_index_t{Shape::kN}) % Shape::kclusterN == 0 &&
           integer_divide_ceil(M, long_index_t{Shape::kM}) % Shape::kclusterM == 0;
}

/**
 * @brief The MxTdmGemmTraits an M x N x K problem needs from an instance of Problem's tile and
 *        types.
 */
template <typename Problem>
CK_TILE_HOST_DEVICE constexpr MxTdmShapeTraits
MxTdmSelectTraits(long_index_t M, long_index_t N, long_index_t K)
{
    using Shape               = typename Problem::BlockGemmShape;
    const auto spans          = MxTdmSpans<Problem>(M, N, K);
    constexpr index_t atom_k  = Shape::WarpTile::at(number<2>{});
    const long_index_t k_tail = K % Shape::kK;
    return {M % Shape::kM != 0,
            N % Shape::kN != 0,
            spans.wide_a(),
            spans.wide_b(),
            spans.wide_e(),
            // A partial tile of every K step runs in the loop (comp_tdm_scheduled's GetFullTiles).
            k_tail > Shape::kK - atom_k
                ? 0
                : static_cast<index_t>(integer_divide_ceil(k_tail, atom_k))};
}

/**
 * @brief Problem of an MX TDM GEMM pipeline (comp_tdm_scheduled, comp_tdm_ring): E = A @ B^T.
 *
 * A is M x K and B is N x K, both K-contiguous (RCR); E is M x N row-major. A and B are
 * pk_fp4_t, pk_fp6x16_t, fp8_t or bf8_t of the same width, with one E8M0 scale per 32 K values in
 * the K-major layout [ceil(K / 128)][M or N][4] (see mx_scale_to_kmajor in
 * host/mx_processing.hpp). ODataType (E) is fp8_t (saturating), half_t or bf16_t. K is a multiple
 * of 32 and at least tile_k; FP6 K is any multiple of 16 (whole 16-value packs). A partial last
 * tile is zero-filled past K by the TDM, so the last FP6 scale may cover the K % 32 values left;
 * every scale, padding included, must be finite. Each pipeline narrows these (its
 * GetUnsupportedReason).
 *
 * BlockGemmShape is a TileGemmShape: block tile (tile_m, tile_n, tile_k), block warps 2x2x1,
 * 4x1x1 or 1x4x1 and warp tile 32x16x128 (FP4) or 16x16x128: the scaled WMMA atom. A
 * ClusterTileGemmShape adds the cluster (kclusterM M tiles by kclusterN N tiles, kclusterK 1):
 * A tiles are multicast along N, B tiles along M. A TileGemmShape is no cluster launch.
 *
 * An MxGemmPipelineProblem with float accumulators, PassThrough element functions and E8M0
 * scales per 32 K values, plus ODataType; kBlockSize follows its convention (warps x
 * get_warp_size()). Traits is an MxTdmGemmTraits. Scheduler must be Intrawave: the pipeline is
 * one explicitly scheduled loop in which every wave interleaves its LDS reads and WMMAs.
 *
 * TailNum is comp_tdm_scheduled's K loop variant, as in CK's GemmPipelineProblem: TailNumber N
 * for a count of whole K tiles congruent to N modulo the policy's LdsBuffers (One and Two; Three
 * with 3 buffers; with 2, One is odd and Two even), picked on the host by the pipeline's
 * TailHandler, one kernel per variant; TailNumber::Full runs any count, its remainder chosen at
 * run time.
 */
template <typename ADataType_,
          typename BDataType_,
          typename ODataType_,
          typename BlockGemmShape_,
          typename Traits_                 = MxTdmGemmTraits<>,
          GemmPipelineScheduler Scheduler_ = GemmPipelineScheduler::Intrawave,
          TailNumber TailNum_              = TailNumber::Full>
struct MxGemmTdmProblem
    : MxGemmPipelineProblem<ADataType_, BDataType_, float, BlockGemmShape_, Traits_, Scheduler_>
{
    using ODataType   = remove_cvref_t<ODataType_>;
    using AccDataType = float;

    static constexpr auto TailNum = TailNum_;
    // Protects the pipelines' TailHandler and WithTailNum, which handle these variants only.
    static_assert(TailNum == TailNumber::One || TailNum == TailNumber::Two ||
                      TailNum == TailNumber::Three || TailNum == TailNumber::Full,
                  "MX TDM GEMM: TailNum is TailNumber::One, Two, Three (3 LDS buffers) or Full");
    /// This Problem with TailNum T.
    template <TailNumber T>
    using WithTailNum = MxGemmTdmProblem<ADataType_,
                                         BDataType_,
                                         ODataType_,
                                         BlockGemmShape_,
                                         Traits_,
                                         Scheduler_,
                                         T>;

    // Protects the TDM descriptors and the host reference, which read A and B rows of K values
    // and write E rows of N values.
    static_assert(
        std::is_same_v<typename MxGemmTdmProblem::ALayout, tensor_layout::gemm::RowMajor> &&
            std::is_same_v<typename MxGemmTdmProblem::BLayout, tensor_layout::gemm::ColumnMajor> &&
            std::is_same_v<typename MxGemmTdmProblem::CLayout, tensor_layout::gemm::RowMajor>,
        "MX TDM GEMM: A and B are K-contiguous and C row-major (RCR)");
};

} // namespace ck_tile
