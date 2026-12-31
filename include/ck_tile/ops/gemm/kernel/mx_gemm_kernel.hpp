// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/ops/gemm/kernel/gemm_tile_partitioner.hpp"
#include "ck_tile/ops/gemm/kernel/universal_gemm_kernel.hpp"
#include "ck_tile/ops/gemm/pipeline/mx_gemm_tdm_problem.hpp"

namespace ck_tile {

/**
 * @brief Host arguments of MxGemmKernel: the UniversalGemmHostArgs plus the A and B scale pointers.
 * @note On the gfx125 TDM pipelines, IsMxTdmShapeSupported describes the scale layout the kernel
 *       reads, the K values each configuration accepts, and the scale padding a K tail (K not a
 *       multiple of KPerBlock) needs.
 */
template <index_t NumATensor = 1, index_t NumBTensor = 1, index_t NumDTensor = 0>
struct MxGemmHostArgs : public UniversalGemmHostArgs<NumATensor, NumBTensor, NumDTensor>
{
    using BaseHostArgs = UniversalGemmHostArgs<NumATensor, NumBTensor, NumDTensor>;

    CK_TILE_HOST explicit MxGemmHostArgs(const std::array<const void*, NumATensor>& as_ptr_,
                                         const std::array<const void*, NumATensor>& as_scale_ptr_,
                                         const std::array<const void*, NumBTensor>& bs_ptr_,
                                         const std::array<const void*, NumBTensor>& bs_scale_ptr_,
                                         const std::array<const void*, NumDTensor>& ds_ptr_,
                                         void* e_ptr_,
                                         index_t k_batch_,
                                         index_t M_,
                                         index_t N_,
                                         index_t K_,
                                         const std::array<index_t, NumATensor>& stride_As_,
                                         const std::array<index_t, NumBTensor>& stride_Bs_,
                                         const std::array<index_t, NumDTensor>& stride_Ds_,
                                         index_t stride_E_)
        : BaseHostArgs(as_ptr_,
                       bs_ptr_,
                       ds_ptr_,
                       e_ptr_,
                       k_batch_,
                       M_,
                       N_,
                       K_,
                       stride_As_,
                       stride_Bs_,
                       stride_Ds_,
                       stride_E_),
          as_scale_ptr(as_scale_ptr_),
          bs_scale_ptr(bs_scale_ptr_)
    {
    }

    const std::array<const void*, NumATensor> as_scale_ptr;
    const std::array<const void*, NumBTensor> bs_scale_ptr;
};

template <index_t NumATensor = 1, index_t NumBTensor = 1, index_t NumDTensor = 0>
struct MxGemmKernelArgs : public UniversalGemmKernelArgs<NumATensor, NumBTensor, NumDTensor>
{
    const std::array<const void*, NumATensor> as_scale_ptr;
    const std::array<const void*, NumBTensor> bs_scale_ptr;
};

/// Kernel arguments of an MxGemmKernel with cluster-fused split-K (MxGemmKernel::kClusterSplitK):
/// MxGemmKernelArgs plus the workspace the splits exchange their partial C tiles through. The
/// workspace starts out null (MxGemmKernel::MakeKernelArgs); set it with
/// MxGemmKernel::SetWorkSpacePointer to MxGemmKernel::GetWorkSpaceSize bytes of device memory.
template <index_t NumATensor = 1, index_t NumBTensor = 1, index_t NumDTensor = 0>
struct MxGemmClusterSplitKKernelArgs : public MxGemmKernelArgs<NumATensor, NumBTensor, NumDTensor>
{
    void* workspace_ptr;
};

namespace detail {
// The operand types MxGemmKernel takes K tails for on the TDM pipelines in any pair.
template <typename T>
inline constexpr bool is_mx_tdm_k_tail_operand_v =
    std::is_same_v<T, fp8_t> || std::is_same_v<T, pk_fp4_t>;

// MxGemmKernel on the TDM pipelines takes K tails for the following operands: A, B are either fp8_t
// or pk_fp4_t or A = B = pk_fp6x16_t.
template <typename A, typename B>
inline constexpr bool is_mx_tdm_k_tail_pair_v =
    (is_mx_tdm_k_tail_operand_v<A> && is_mx_tdm_k_tail_operand_v<B>) ||
    (std::is_same_v<A, pk_fp6x16_t> && std::is_same_v<B, pk_fp6x16_t>);
} // namespace detail

/**
 * @brief Whether these operands, layouts and scales are K-tail configurations, for which
 *        MxGemmKernel takes K tails on the gfx125 TDM pipelines (see IsMxTdmShapeSupported).
 * @details The K-tail configurations: fp8_t or pk_fp4_t on each side (any pair), or pk_fp6x16_t
 *          on both sides; 32-element scales packed four to an int32; a row-major A and a
 *          column-major B, so that K is the contiguous dimension of both. IsMxTdmShapeSupported
 *          also requires a KPerBlock that is a multiple of ScaleBlockSize * KXdlPack;
 *          MxGroupedGemmKernel takes no K tails.
 * @tparam ADataType      Element type of A (cv and reference qualifiers are ignored).
 * @tparam BDataType      Element type of B (cv and reference qualifiers are ignored).
 * @tparam ALayout        Layout of A.
 * @tparam BLayout        Layout of B.
 * @tparam ScaleBlockSize Elements per scale.
 * @tparam KXdlPack       Scale blocks per packed int32 of scales.
 */
template <typename ADataType,
          typename BDataType,
          typename ALayout,
          typename BLayout,
          index_t ScaleBlockSize,
          index_t KXdlPack>
inline constexpr bool is_mx_tdm_k_tail_config_v =
    detail::is_mx_tdm_k_tail_pair_v<remove_cvref_t<ADataType>, remove_cvref_t<BDataType>> &&
    ScaleBlockSize == 32 && KXdlPack == 4 &&
    std::is_same_v<ALayout, tensor_layout::gemm::RowMajor> &&
    std::is_same_v<BLayout, tensor_layout::gemm::ColumnMajor>;

/**
 * @brief Host shape checks for MX GEMM on the gfx125 TDM pipelines.
 * @details For TDM pipelines UniversalGemmKernel::IsSupportedArgument checks only tensor size and
 *          split-K and skips its shape checks, so MxGemmKernel applies these checks instead.
 *
 *          Scale layout. The A scales are an M' x S matrix and the B scales an N' x S matrix, one
 *          row per row of A or column of B, where M' (N') is M (N) rounded up to a multiple of
 *          the warp tile M (N) (MxGemmKernel::MThreadPerXdl and NThreadPerXdl); the rows past M
 *          (N) are padding rows. S is ceil(K / ScaleBlockSize) scale blocks rounded up to a
 *          multiple of KXdlPack, one int32 scale pack per ScaleBlockSize * KXdlPack elements of K;
 *          the columns past ceil(K / ScaleBlockSize) are padding columns. Both matrices are
 *          pre-shuffled with preShuffleScaleBuffer_gfx1250<ScaleType, ScaleBlockSize, true>
 *          (ck_tile/host/mx_processing.hpp), passing the padded row count, S and the warp tile
 *          M (N), and the device buffers hold every padding row and column, because the kernel
 *          can read any of them.
 *
 *          K tails. A K tail is a K that is not a multiple of KPerBlock, so the last K tile is
 *          partial. With AllowKTail and a KPerBlock that is a multiple of
 *          ScaleBlockSize * KXdlPack, the K-tail configurations (is_mx_tdm_k_tail_config_v)
 *          accept a K that is a multiple of the PackedSize of A and of B (any K for fp8_t, an even
 *          K for pk_fp4_t, a multiple of 16 for pk_fp6x16_t); it need not be a multiple of
 *          ScaleBlockSize, of
 *          ScaleBlockSize * KXdlPack or of KPerBlock. The TDM writes zeros to LDS for the A and B
 *          elements past K, so a partial last K tile needs no masking. When K is not a multiple of
 *          ScaleBlockSize, the last scale block covers only the remaining K % ScaleBlockSize
 *          elements. Every scale must be finite, padding rows and columns included: the kernel
 *          multiplies the zeros past K by the padding columns of the last scale pack and, when a K
 *          tile holds more than one scale pack, by scales of later rows of A (columns of B) (see
 *          MxGemmKernel::GetScalePacksK). NaN x 0 is NaN, so a NaN scale there turns the result of
 *          its own row (column), or of an earlier one, into NaN. Pad with a finite value, for
 *          example 0x00, which is finite for e8m0_t, e5m3_t and e4m3_t (0x7F is 1.0 for e8m0_t but
 *          NaN for e4m3_t). The scale types default-construct to their NaN encoding, so padding
 *          left at its default value is not finite.
 *
 *          The checks reject:
 *          - K <= 0;
 *          - K > INT_MAX - 2 * max(KPerBlock, ScaleBlockSize * KXdlPack): the rounded-up K loop and
 *            scale pack counts, or the K window offset the pipelines reach after the last K tile,
 *            (GetLoopNum(K) + 1) * KPerBlock, would overflow index_t;
 *          - without K-tail support (AllowKTail false, a configuration outside
 *            is_mx_tdm_k_tail_config_v, or a KPerBlock that is not a multiple of
 *            ScaleBlockSize * KXdlPack): K not a multiple of ScaleBlockSize * KXdlPack or of
 *            KPerBlock (a caller pads K to a multiple of both, with zero A and B elements and
 *            finite scales);
 *          - for a packed A or B (PackedSize > 1, such as pk_fp4_t or pk_fp6x16_t), a stride or a
 *            contiguous extent that is not a whole number of packs: the TDM load
 *            (tile_window::tdm_load_to_lds) divides both by PackedSize and rounds down. The
 *            contiguous extent is K for a row-major A and a column-major B, M for a column-major
 *            A and N for a row-major B.
 *          Apart from that, M and N are not checked: TDM clips partial tiles in hardware.
 *          MxGemmKernel::IsTdmShapeSupported adds one check that depends on M and N: the B-scale
 *          matrix (N' x S), and the A-scale matrix (M' x S, or one M tile of it when the kernel
 *          shifts the A-scale pointer per M tile), must each be smaller than 2^31 bytes.
 *          The function takes the operand types and tile constants rather than a kernel, so it
 *          can also be checked for operand types that the TDM pipelines cannot instantiate yet.
 * @tparam ADataType      Type of A.
 * @tparam BDataType      Type of B.
 * @tparam ALayout        Layout of A (tensor_layout::gemm::RowMajor or ColumnMajor).
 * @tparam BLayout        Layout of B (tensor_layout::gemm::RowMajor or ColumnMajor).
 * @tparam KPerBlock      K tile size.
 * @tparam ScaleBlockSize Elements per scale (16 or 32).
 * @tparam KXdlPack       Scale blocks per packed int32 of scales (the pipeline's KXdlPackEff).
 * @tparam AllowKTail     Whether the K-tail configurations accept K that is not a multiple of
 *                        ScaleBlockSize * KXdlPack or of KPerBlock, when KPerBlock is a multiple
 *                        of ScaleBlockSize * KXdlPack. The default, false, keeps
 *                        those checks for every configuration. MxGemmKernel::IsSupportedArgument
 *                        passes true; MxGroupedGemmKernel::IsSupportedArgument also checks every
 *                        group with false.
 * @param M        Rows of A and C.
 * @param N        Columns of B and C.
 * @param K        Reduction length.
 * @param stride_A Stride of A in elements, as in MxGemmHostArgs.
 * @param stride_B Stride of B in elements, as in MxGemmHostArgs.
 * @return true if the shape passes these checks.
 */
template <typename ADataType,
          typename BDataType,
          typename ALayout,
          typename BLayout,
          index_t KPerBlock,
          index_t ScaleBlockSize,
          index_t KXdlPack,
          bool AllowKTail = false>
CK_TILE_HOST bool
IsMxTdmShapeSupported(index_t M, index_t N, index_t K, index_t stride_A, index_t stride_B)
{
    static_assert(KPerBlock > 0 && ScaleBlockSize > 0 && KXdlPack > 0);
    using A = remove_cvref_t<ADataType>;
    using B = remove_cvref_t<BDataType>;
    constexpr bool kKTailSupported =
        AllowKTail && is_mx_tdm_k_tail_config_v<A, B, ALayout, BLayout, ScaleBlockSize, KXdlPack> &&
        KPerBlock % (ScaleBlockSize * KXdlPack) == 0;
    const auto reject = [](const auto&... reason) {
        if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
        {
            CK_TILE_ERROR("MX GEMM with a TDM pipeline ", reason..., "!");
        }
        return false;
    };
    if(K <= 0)
    {
        return reject("requires K > 0");
    }
    // GetLoopNum and MxGemmKernel::GetScalePacksK round K up as (K + d - 1) / d with d = KPerBlock
    // and d = ScaleBlockSize * KXdlPack respectively, and the pipelines, which load one K tile past
    // the last when the loop count is odd, move their K windows up to
    // (GetLoopNum(K) + 1) * KPerBlock <= K + 2 * KPerBlock - 1; none of them may overflow index_t.
    constexpr index_t kKRoundUp = max(KPerBlock, ScaleBlockSize * KXdlPack);
    constexpr index_t kMaxK     = numeric<index_t>::max() - 2 * kKRoundUp;
    if(K > kMaxK)
    {
        return reject("requires K <= INT_MAX - 2 * max(KPerBlock, ScaleBlockSize * KXdlPack) = ",
                      kMaxK);
    }
    if constexpr(!kKTailSupported)
    {
        if(K % (ScaleBlockSize * KXdlPack) != 0)
        {
            return reject("requires K to be a multiple of ScaleBlockSize * KXdlPack = ",
                          ScaleBlockSize * KXdlPack);
        }
        if(K % KPerBlock != 0)
        {
            return reject("requires K to be a multiple of KPerBlock = ", KPerBlock);
        }
    }
    if constexpr(numeric_traits<A>::PackedSize > 1)
    {
        constexpr index_t pack = numeric_traits<A>::PackedSize;
        if(stride_A % pack != 0)
        {
            return reject("requires the stride of a packed A to be a multiple of its pack size ",
                          pack);
        }
        if(std::is_same_v<ALayout, tensor_layout::gemm::ColumnMajor> && M % pack != 0)
        {
            return reject(
                "requires M of a column-major packed A to be a multiple of its pack size ", pack);
        }
        if(std::is_same_v<ALayout, tensor_layout::gemm::RowMajor> && K % pack != 0)
        {
            return reject("requires K of a row-major packed A to be a multiple of its pack size ",
                          pack);
        }
    }
    if constexpr(numeric_traits<B>::PackedSize > 1)
    {
        constexpr index_t pack = numeric_traits<B>::PackedSize;
        if(stride_B % pack != 0)
        {
            return reject("requires the stride of a packed B to be a multiple of its pack size ",
                          pack);
        }
        if(std::is_same_v<BLayout, tensor_layout::gemm::RowMajor> && N % pack != 0)
        {
            return reject("requires N of a row-major packed B to be a multiple of its pack size ",
                          pack);
        }
        if(std::is_same_v<BLayout, tensor_layout::gemm::ColumnMajor> && K % pack != 0)
        {
            return reject(
                "requires K of a column-major packed B to be a multiple of its pack size ", pack);
        }
    }
    return true;
}

template <typename TilePartitioner_, typename GemmPipeline_, typename EpiloguePipeline_>
struct MxGemmKernel
    : public UniversalGemmKernel<TilePartitioner_,
                                 GemmPipeline_,
                                 EpiloguePipeline_,
                                 MxGemmKernel<TilePartitioner_, GemmPipeline_, EpiloguePipeline_>>
{
    using BaseKernel =
        UniversalGemmKernel<TilePartitioner_,
                            GemmPipeline_,
                            EpiloguePipeline_,
                            MxGemmKernel<TilePartitioner_, GemmPipeline_, EpiloguePipeline_>>;

    using TilePartitioner  = remove_cvref_t<TilePartitioner_>;
    using MxGemmPipeline   = remove_cvref_t<GemmPipeline_>;
    using EpiloguePipeline = remove_cvref_t<EpiloguePipeline_>;

    template <typename T>
    using has_k_major_scales = decltype(T::kKMajorScales);
    template <typename T>
    using has_grid_x_walks_n = decltype(T::kGridXWalksN);
    template <typename T>
    using has_lds_capacity = decltype(T::kLdsCapacityBytes);
    template <typename T>
    using has_unsupported_reason =
        decltype(T::GetUnsupportedReason(index_t{}, index_t{}, index_t{}));

    /// The pipeline reads K-major scales, [ceil(K / 128)][MN] int32 packs (comp_tdm_scheduled,
    /// comp_tdm_ring): the scale windows view that layout, and the A pointers are not shifted to
    /// the M tile.
    static constexpr bool kKMajorScales = []() {
        if constexpr(is_detected<has_k_major_scales, MxGemmPipeline>{})
            return MxGemmPipeline::kKMajorScales;
        else
            return false;
    }();
    /// The pipeline checks a problem itself (GetUnsupportedReason(M, N, K), the MX TDM pipelines):
    /// IsSupportedArgument runs that check, with packed operands and E at k_batch == 1, instead of
    /// the generic MX TDM checks.
    static constexpr bool kPipelineChecks = is_detected<has_unsupported_reason, MxGemmPipeline>{};

    template <typename T>
    using has_cluster_split_k = decltype(T::kClusterSplitK);
    /**
     * Cluster-fused split-K, selected by the pipeline (comp_tdm_v3 with Policy::kClusterSplitK).
     * With k_batch > 1, the k_batch splits of a C tile run in the z dimension of the workgroup
     * cluster: launch GridSize(M, N, k_batch) in clusters of ClusterSize(k_batch), the
     * kclusterM x kclusterN cluster of the block shape times k_batch, at most 16 workgroups.
     * Each split stages its partial C tile in LDS and, with TDM stores, writes the rows the other
     * splits reduce into its own M x N slice of the workspace (GetWorkSpaceSize,
     * SetWorkSpacePointer). One cluster barrier, between a cluster-scope release and acquire,
     * orders the exchange; then split z loads row band z of the tile from the other splits'
     * slices, adds its own partial (still in LDS), and stores the band into C. No counter, no
     * zeroed C and no residency condition: the cluster's workgroups are co-scheduled. Needs the
     * TDM epilogue (whose LDS staging it reuses) with a PassThrough AccElementwise, a row-major C,
     * and the checks of IsSupportedArgument. The partial tiles are exchanged in C's type: each is
     * rounded once before the fp32 sum (k_batch roundings, as with the atomic split-K). Launch
     * with ClusterSize(k_batch); the kernel traps on a cluster without the k_batch z planes. With
     * k_batch == 1 the kernel runs as without it.
     */
    static constexpr bool kClusterSplitK = []() {
        if constexpr(is_detected<has_cluster_split_k, MxGemmPipeline>{})
            return static_cast<bool>(MxGemmPipeline::kClusterSplitK);
        else
            return false;
    }();

    // The MX TDM pipelines' partitioner and LDS budget.
    static constexpr bool CheckPipelineConfig()
    {
        if constexpr(is_detected<has_grid_x_walks_n, MxGemmPipeline>{})
        {
            static_assert(
                !MxGemmPipeline::kGridXWalksN ||
                    std::is_same_v<
                        TilePartitioner,
                        GemmTile2DNMajorPartitioner<typename MxGemmPipeline::BlockGemmShape>>,
                "MX GEMM: the pipeline walks N tiles along grid x and M tiles along grid y, with "
                "its cluster over both, as GemmTile2DNMajorPartitioner of its shape");
        }
        if constexpr(is_detected<has_lds_capacity, MxGemmPipeline>{})
        {
            static_assert(max(MxGemmPipeline::GetSmemSize(), EpiloguePipeline::GetSmemSize()) <=
                              MxGemmPipeline::kLdsCapacityBytes,
                          "MX GEMM: the pipeline's and the epilogue's LDS exceed the capacity");
        }
        return true;
    }
    static_assert(CheckPipelineConfig());

    /// Whether this TDM pipeline runs MX split-K correctly with a split-K-capable epilogue: only
    /// a pipeline that declares kSupportsTdmSplitK (comp_tdm_v3). The others keep the TDM
    /// split-K rejection whatever the epilogue.
    using BaseKernel::kPipelineSupportsTdmSplitK;

    using BaseKernel::PersistentKernel;
    using typename BaseKernel::AsLayout;
    using typename BaseKernel::BsLayout;
    using typename BaseKernel::CLayout;
    using typename BaseKernel::DsLayout;

    using typename BaseKernel::ADataType;
    using typename BaseKernel::BDataType;
    using typename BaseKernel::EDataType;

    using BaseKernel::NumATensor;
    using BaseKernel::NumBTensor;
    using BaseKernel::NumDTensor;

    using BaseKernel::GetBlockId;
    using BaseKernel::GetGridSize;
    using BaseKernel::GetNumTiles;
    using BaseKernel::GetSmemSize;
    using typename BaseKernel::SplitKBatchOffset;

    using BaseKernel::APackedSize;
    using BaseKernel::BPackedSize;

    using BaseKernel::I1;

    using AElementWise = remove_cvref_t<typename MxGemmPipeline::AElementWise>;
    using BElementWise = remove_cvref_t<typename MxGemmPipeline::BElementWise>;

    using BlockGemmShape = remove_cvref_t<typename MxGemmPipeline::BlockGemmShape>;

    static constexpr int MThreadPerXdl = BlockGemmShape::WarpTile::at(number<0>{});
    static constexpr int NThreadPerXdl = BlockGemmShape::WarpTile::at(number<1>{});

    static constexpr int BlockScaleSize = MxGemmPipeline::ScaleBlockSize;
    using ScalePtrType                  = const int32_t*;
    // Padding flags pulled from pipeline so the kernel can pad the (unscaled) C and scale views
    // consistently with the A/B views that the pipeline already pads via
    // Underlying::MakeA/BBlockWindows.
    static constexpr bool kPadM = MxGemmPipeline::kPadM;
    static constexpr bool kPadN = MxGemmPipeline::kPadN;
    static constexpr bool kPadK = MxGemmPipeline::kPadK;

    // ------------------------------------------------------------------
    // Compile-time padding-support invariants for the MX comp-async pipeline.
    //
    //   - K padding is NOT supported: async_load_tile issues vector buffer reads whose
    //     OOB check is per-vector-start, so a vector that straddles the K pad boundary
    //     pulls in data from the adjacent row / next K tile rather than zero. The packed
    //     scale tile has the same vector-load property. Until the async path learns how
    //     to do per-element pad masking, we forbid kPadK at compile time.
    //
    //   - kPadM / kPadN are supported only when the GEMM has at least one full block
    //     along that dimension; the CShuffleEpilogue's LDS shuffle uses thread positions
    //     that do not all participate when the entire dimension is smaller than a tile
    //     (resulting in zeros being written into in-range output rows). The "entire
    //     dimension < tile" case is rejected at runtime in IsSupportedArgument; we
    //     cannot statically catch it because M and N are runtime values.
    // ------------------------------------------------------------------
    static_assert(!kPadK,
                  "MX GEMM (comp-async pipeline): K padding (kPadK = true) is not supported. "
                  "The async vector loads do not mask elements that straddle the K pad "
                  "boundary, so partial K tiles produce silently wrong results. Choose K so "
                  "that K is a multiple of KPerBlock * k_batch.");

    // Single source of truth for the split-K atomic-add precondition, shared by the runtime
    // check in IsSupportedArgument and the atomic_add dispatch in operator(). Split-K
    // accumulates each k_id's partial C tile with atomic_add; the CShuffle epilogue can only
    // emit atomic_add for fp16/bf16 outputs when the C vector size is even. For an odd vector
    // size that combination is not instantiated, so such a config cannot run split-K.
    // Epilogues must opt in by declaring kAtomicAddRequiresEvenVectorSize, and one whose store
    // always overwrites (SupportsSplitK == false, e.g. TdmEpilogue) cannot reduce split-K outputs
    // even if it declares that marker.
    template <typename T>
    using AtomicAddRequiresEvenVectorSize = decltype(T::kAtomicAddRequiresEvenVectorSize);

    static constexpr bool kSplitKAtomicAddSupported = [] {
        if constexpr(epilogue_can_accumulate_v<EpiloguePipeline> &&
                     is_detected<AtomicAddRequiresEvenVectorSize, EpiloguePipeline>::value)
            return !EpiloguePipeline::kAtomicAddRequiresEvenVectorSize ||
                   EpiloguePipeline::GetVectorSizeC() % 2 == 0;
        else
            return false; // Unmarked or overwriting epilogues cannot reduce split-K outputs.
    }();

    static_assert(!kClusterSplitK ||
                      (is_tdm_epilogue_v<EpiloguePipeline> && BaseKernel::kIsTdmPipeline &&
                       kPipelineSupportsTdmSplitK && NumDTensor == 0 &&
                       std::is_same_v<CLayout, tensor_layout::gemm::RowMajor>),
                  "MX GEMM cluster-fused split-K: a TDM pipeline with TDM split-K, the TDM "
                  "epilogue, a row-major C and no D tensors");
    // The splits stage their partial tiles through the epilogue's cast, which applies
    // AccElementwise: a map other than the identity would be applied to every partial, not once
    // to their sum.
    static_assert(
        []() {
            if constexpr(kClusterSplitK)
                return std::is_same_v<typename EpiloguePipeline::AccElementwise,
                                      element_wise::PassThrough>;
            else
                return true;
        }(),
        "MX GEMM cluster-fused split-K: the epilogue's AccElementwise must be PassThrough");

    static constexpr index_t MXdlPackEff = MxGemmPipeline::MXdlPackEff;
    static constexpr index_t NXdlPackEff = MxGemmPipeline::NXdlPackEff;
    static constexpr index_t KXdlPackEff = MxGemmPipeline::KXdlPackEff;

    // MxGroupedGemmKernel derives from this kernel, so this covers it too.
    static_assert(!BaseKernel::kIsGemmKernelOnlyPipeline,
                  "MX GEMM does not support this pipeline (validated with the plain GEMM kernel "
                  "only)");

    // Protects the K loop of the TDM pipelines' block GEMM (BlockGemmARegBRegCRegV1): it runs
    // KPerBlock / (WarpTile K) warp GEMMs per K tile (KIterPerWarp) and drops any remainder, so a
    // K tile that is not a whole number of warp tiles would skip K values in every K tile.
    // IsMxTdmShapeSupported checks K, not KPerBlock against the warp tile.
    static_assert(!BaseKernel::kIsTdmPipeline ||
                      TilePartitioner::KPerBlock % BlockGemmShape::WarpTile::at(number<2>{}) == 0,
                  "MX GEMM (TDM pipelines): KPerBlock must be a multiple of WarpTile K.");

    // Large tensor support (when M is large, N and K are relatively small): RunGemm shifts the
    // A / E / A-scale base pointers by the M tile and clamps kargs.M, so those descriptors span
    // at most one M tile however large M is. Not with cluster-fused split-K, whose reduction
    // addresses C and the workspace by the tile's origin in all of M.
    static constexpr bool kOffsetPtrsByTileCoords =
        !kKMajorScales && !kClusterSplitK &&
        std::is_same_v<tensor_layout::gemm::RowMajor,
                       remove_cvref_t<std::tuple_element_t<0, AsLayout>>> &&
        std::is_same_v<tensor_layout::gemm::RowMajor, CLayout> && !BaseKernel::ClusterLaunch;

    // The shift leaves ds_ptr at its base while clamping kargs.M, so the D windows would be built
    // at origin 0 and every workgroup would read D rows [0, MPerBlock). Before enabling D here,
    // shift ds_ptr alongside e_ptr and fold the Ds layouts into kOffsetPtrsByTileCoords.
    static_assert(!kOffsetPtrsByTileCoords || NumDTensor == 0,
                  "MX GEMM: the per-M-tile base-pointer shift does not offset the D pointers.");

    // The shift shifts every A pointer by stride_As[i], which is a row offset only for RowMajor A,
    // but the predicate above inspects AsLayout[0] alone.
    static_assert(!kOffsetPtrsByTileCoords || NumATensor == 1,
                  "MX GEMM: the per-M-tile base-pointer shift assumes a single RowMajor A.");

    // A scales are laid out [packs_m][row stride][MThreadPerXdl], so shifting by
    // (block_idx_m / MXdlPackEff) * GetScalePacksKRowStride(K) lands on the tile only if it
    // starts a whole MThreadPerXdl row group.
    static_assert(!kOffsetPtrsByTileCoords ||
                      (TilePartitioner::MPerBlock / MXdlPackEff) % MThreadPerXdl == 0,
                  "MX GEMM: the per-M-tile A-scale shift needs MPerBlock / MXdlPackEff to be a "
                  "multiple of MThreadPerXdl.");

    CK_TILE_HOST_DEVICE static constexpr bool IsLargeTensorMOffsettingSupported()
    {
        return kOffsetPtrsByTileCoords;
    }

    // Large B support: the B descriptors index elements in index_t, so a view over all of a
    // column-major B wraps once N * K reaches 2^31 elements, which for packed fp4 is only 1 GiB.
    // RunGemm shifts the B / B-scale base pointers by the N tile and builds those views over that
    // one tile, so the large-tensor guard checks one N tile of B (NPerBlock * K elements). C still
    // spans all of N, so kargs.N is clamped only for the B views. PermuteB stores B as
    // (K0, N, K1), where adjacent N are K1 elements apart rather than stride_Bs[i], so the shift
    // would land elsewhere.
    static constexpr bool kOffsetBPtrsByTileCoords =
        !kKMajorScales && !MxGemmPipeline::Preshuffle && !BaseKernel::kIsTdmPipeline &&
        !BlockGemmShape::PermuteB &&
        std::is_same_v<tensor_layout::gemm::ColumnMajor,
                       remove_cvref_t<std::tuple_element_t<0, BsLayout>>> &&
        !BaseKernel::ClusterLaunch;

    // The shift shifts every B pointer by stride_Bs[i], which is an N offset only for a
    // ColumnMajor B, but the predicate above inspects BsLayout[0] alone.
    static_assert(!kOffsetBPtrsByTileCoords || NumBTensor == 1,
                  "MX GEMM: the per-N-tile base-pointer shift assumes a single ColumnMajor B.");

    // B scales are laid out [packs_n][row stride][NThreadPerXdl], so shifting by
    // (block_idx_n / NXdlPackEff) * GetScalePacksKRowStride(K) lands on the tile only if it
    // starts a whole NThreadPerXdl row group.
    static_assert(!kOffsetBPtrsByTileCoords ||
                      (TilePartitioner::NPerBlock / NXdlPackEff) % NThreadPerXdl == 0,
                  "MX GEMM: the per-N-tile B-scale shift needs NPerBlock / NXdlPackEff to be a "
                  "multiple of NThreadPerXdl.");

    CK_TILE_HOST_DEVICE static constexpr bool IsLargeTensorNOffsettingSupported()
    {
        return kOffsetBPtrsByTileCoords;
    }

    // Number of int32 scale packs in each row of the packed scale views. Each pack covers
    // BlockScaleSize * KXdlPackEff elements of K; the count rounds up, so it includes a partial
    // last pack when K is not a multiple of BlockScaleSize * KXdlPackEff.
    //
    // On a K tail the kernel reads scales that multiply only the zeros the TDM loads for A and B
    // past K. NaN x 0 is NaN, so every scale the caller passes, padding included, must be finite.
    // Those reads are:
    // - the K padding columns, if any, of the last pack, GetScalePacksK(K) - 1;
    // - on the TDM pipelines, when a K tile holds more than one scale pack and K is not a
    //   multiple of KPerBlock, the packs p >= P = GetScalePacksK(K) that the last K tile can
    //   read, because the scale views are not padded in K. For row r of the view, pack p is pack
    //   p % P of row r + (p / P) * MThreadPerXdl (for B, NThreadPerXdl): a scale of a later row,
    //   which can be one of the caller's M or N padding rows. Reads past the end of the view (for
    //   an A view shifted to its M tile, the end of that tile) return 0.
    // The pipelines also load one scale tile past the last K tile when the loop count is odd;
    // those values are never used.
    CK_TILE_HOST_DEVICE static constexpr index_t GetScalePacksK(index_t K)
    {
        return integer_divide_ceil(K, BlockScaleSize * KXdlPackEff);
    }

    template <typename T>
    using has_scale_packs_k_align = decltype(T::kScalePacksKAlign);
    // Scale packs per row of the A-scale layout, for the per-M-tile pointer shift: GetScalePacksK,
    // rounded up to whole K tiles when the pipeline's scale layout holds them
    // (GemmPipeline::kScalePacksKAlign > 1: comp_tdm_v3 with the swizzled layout, that is with
    // kMxScaleLds or kMxScaleWide active).
    CK_TILE_HOST_DEVICE static constexpr index_t GetScalePacksKRowStride(index_t K)
    {
        if constexpr(is_detected<has_scale_packs_k_align, MxGemmPipeline>{})
        {
            if constexpr(MxGemmPipeline::kScalePacksKAlign > 1)
            {
                return integer_least_multiple(GetScalePacksK(K), MxGemmPipeline::kScalePacksKAlign);
            }
            else
            {
                return GetScalePacksK(K);
            }
        }
        else
        {
            return GetScalePacksK(K);
        }
    }

    using KernelArgs =
        std::conditional_t<kClusterSplitK,
                           MxGemmClusterSplitKKernelArgs<NumATensor, NumBTensor, NumDTensor>,
                           MxGemmKernelArgs<NumATensor, NumBTensor, NumDTensor>>;

    CK_TILE_HOST static constexpr KernelArgs
    MakeKernelArgs(const MxGemmHostArgs<NumATensor, NumBTensor, NumDTensor>& hostArgs)
    {
        const MxGemmKernelArgs<NumATensor, NumBTensor, NumDTensor> mx_kargs{
            {hostArgs.as_ptr,
             hostArgs.bs_ptr,
             hostArgs.ds_ptr,
             hostArgs.e_ptr,
             hostArgs.M,
             hostArgs.N,
             hostArgs.K,
             hostArgs.stride_As,
             hostArgs.stride_Bs,
             hostArgs.stride_Ds,
             hostArgs.stride_E,
             hostArgs.k_batch,
             hostArgs.async_input_scheduler},
            hostArgs.as_scale_ptr,
            hostArgs.bs_scale_ptr};
        if constexpr(kClusterSplitK)
            return KernelArgs{mx_kargs, nullptr}; // the workspace: SetWorkSpacePointer
        else
            return mx_kargs;
    }

    /// Cluster-fused split-K (kClusterSplitK): the bytes of device workspace a launch with these
    /// arguments needs, k_batch slices of M x N elements of C's type (none for k_batch == 1).
    /// 0 for every other kernel.
    CK_TILE_HOST static std::size_t GetWorkSpaceSize(const KernelArgs& kargs)
    {
        if constexpr(kClusterSplitK)
        {
            if(kargs.k_batch <= 1 || kargs.M <= 0 || kargs.N <= 0)
                return 0;
            return static_cast<std::size_t>(kargs.k_batch) * static_cast<std::size_t>(kargs.M) *
                   static_cast<std::size_t>(kargs.N) * sizeof(EDataType);
        }
        else
        {
            ignore = kargs;
            return 0;
        }
    }

    /// Cluster-fused split-K (kClusterSplitK): sets the workspace, GetWorkSpaceSize(kargs) bytes
    /// of device memory aligned to 16 bytes. It needs no initialisation and may be reused by the
    /// next launch on the same stream.
    CK_TILE_HOST static void SetWorkSpacePointer(KernelArgs& kargs, void* workspace_ptr)
    {
        static_assert(kClusterSplitK, "MX GEMM: only cluster-fused split-K takes a workspace");
        kargs.workspace_ptr = workspace_ptr;
    }

    /// The workgroup cluster to launch with: ClusterSize() of the block shape, with its z set to
    /// k_batch for cluster-fused split-K (kClusterSplitK).
    CK_TILE_HOST static dim3 ClusterSize(index_t k_batch)
    {
        dim3 cluster = BaseKernel::ClusterSize();
        if constexpr(kClusterSplitK)
            cluster.z = static_cast<unsigned int>(max(k_batch, index_t{1}));
        else
            ignore = k_batch;
        return cluster;
    }
    using BaseKernel::ClusterSize;

    /// For a pipeline that checks problems itself (kPipelineChecks): nullptr if this instance runs
    /// an M x N x K problem, else why not: the pipeline's reason, then E's element offsets past
    /// 2^31 on an epilogue that does not rebase E (kMxTdmWideEReasonMessage).
    CK_TILE_HOST static const char* GetUnsupportedReason(index_t M, index_t N, index_t K)
    {
        static_assert(kPipelineChecks, "MX GEMM: the pipeline does not check problems itself");
        if(const char* why = MxGemmPipeline::GetUnsupportedReason(M, N, K))
            return why;
        if(!BaseKernel::EpilogueRebasesE &&
           MxTdmSpans<typename MxGemmPipeline::Problem>(M, N, K).wide_e())
            return kMxTdmWideEReasonMessage;
        return nullptr;
    }

    /// For a pipeline that checks problems itself (kPipelineChecks): nullptr if this instance runs
    /// `kargs`, else why not. Its operands and E are packed and it runs at k_batch == 1.
    CK_TILE_HOST static const char* GetUnsupportedReason(const KernelArgs& kargs)
    {
        static_assert(kPipelineChecks, "MX GEMM: the pipeline does not check problems itself");
        if(kargs.k_batch != 1)
            return "k_batch must be 1";
        if(kargs.stride_As[0] != kargs.K || kargs.stride_Bs[0] != kargs.K)
            return "A and B must be packed: their strides must be K";
        if(kargs.stride_E != kargs.N)
            return "E must be packed: its stride must be N";
        return GetUnsupportedReason(kargs.M, kargs.N, kargs.K);
    }

    CK_TILE_HOST static bool IsSupportedArgument(const KernelArgs& kargs)
    {
        const bool log = ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING));

        if(kargs.k_batch < 1)
        {
            if(log)
                CK_TILE_ERROR("MX GEMM: k_batch must be >= 1.");
            return false;
        }

        // Cluster-fused split-K reduces in the kernel and stores C with plain stores.
        if constexpr(kClusterSplitK)
        {
            if(kargs.k_batch > 1 && !IsClusterSplitKSupported(kargs))
                return false;
        }
        else if(kargs.k_batch > 1 && !kSplitKAtomicAddSupported)
        {
            if(log)
                CK_TILE_ERROR(
                    "MX GEMM: split-K is unsupported by this epilogue/output vector size.");
            return false;
        }

        // Split-K derives this k_id's logical K start from the row-major SplitKBatchOffset
        // (as_k_split_offset[0]) to offset the packed-scale / flat-B windows; for column-major A
        // that field is stride-scaled, so split-K with non-row-major A is not yet supported.
        // (k_batch == 1 is unaffected -- the offset is 0 and unused.) When col-major A lands for
        // non-preshuffle, extend the split-K K-offset here instead of this reject.
        using ALayout = remove_cvref_t<std::tuple_element_t<0, AsLayout>>;
        if constexpr(!std::is_same_v<ALayout, tensor_layout::gemm::RowMajor>)
        {
            if(kargs.k_batch > 1)
            {
                if(log)
                    CK_TILE_ERROR("MX GEMM: split-K (k_batch > 1) currently requires row-major A.");
                return false;
            }
        }

        // Scales are granular in K: each packed int32_t covers BlockScaleSize * KXdlPackEff
        // consecutive K elements. Every split-K boundary must land on that granularity so that
        // each split can compute a packed-scale K offset. K1 is the WarpTile K, which is a
        // multiple of that granularity for all shipped configs, but be defensive.
        constexpr index_t scale_granularity_k = BlockScaleSize * KXdlPackEff;
        if(kargs.k_batch > 1)
        {
            // splitk_batch_offset allocates K in units of K1 (warp-tile K). If K1 itself is
            // not a multiple of the scale granularity, split-K is not safe.
            constexpr index_t K1 = BlockGemmShape::WarpTile::at(number<2>{});
            static_assert(K1 % scale_granularity_k == 0,
                          "MX GEMM: WarpTile K must be a multiple of BlockScaleSize * KXdlPack "
                          "to support split-K.");
            // Defensive runtime check: K must split evenly along K1 boundaries so that each
            // k_id consumes a whole number of warp-tile K chunks (and therefore a whole
            // number of packed-scale K elements).
            if(kargs.K % (K1 * kargs.k_batch) != 0)
            {
                if(log)
                    CK_TILE_ERROR("MX GEMM: with k_batch > 1, K must be a multiple of WarpTile_K * "
                                  "k_batch so that every split lands on a packed-scale boundary.");
                return false;
            }
        }

        if constexpr(BaseKernel::kIsTdmPipeline)
        {
            // UniversalGemmKernel::IsSupportedArgument skips its shape checks for TDM pipelines.
            // The device check comes last so that the argument checks also run on a host without
            // a gfx125 device.
            // The TDM split-K rejection guards the TDM epilogue, which overwrites C, and the TDM
            // pipelines whose loads are not clipped to a split's K range. A pipeline that
            // declares kSupportsTdmSplitK (comp_tdm_v3) with a split-K-capable epilogue
            // (CShuffle, checked above as kSplitKAtomicAddSupported) adds each split into C
            // atomically, so k_batch > 1 is not rejected here for it. Cluster-fused split-K
            // (kClusterSplitK) stores C once per tile, checked above.
            const index_t tdm_k_batch = !kClusterSplitK && (is_tdm_epilogue_v<EpiloguePipeline> ||
                                                            !kPipelineSupportsTdmSplitK)
                                            ? kargs.k_batch
                                            : 1;
            if(!BaseKernel::IsTdmArgumentSupported("MX GEMM",
                                                   tdm_k_batch,
                                                   kargs.K,
                                                   kargs.as_ptr[0],
                                                   kargs.bs_ptr[0],
                                                   kargs.e_ptr) ||
               !IsTdmShapeSupported(kargs) || !BaseKernel::IsTdmDeviceSupported("MX GEMM"))
            {
                return false;
            }
            // GetUnsupportedReason covers the A, B and E sizes too: the pipeline's Wide traits
            // and the epilogue's E rebase.
            if constexpr(kPipelineChecks)
                return true;
        }

        // Delegate the remaining shape/vector-size checks to the universal kernel. Its split-K
        // checks are those of a split-K that adds into C; cluster-fused split-K writes C once
        // and has its own (IsClusterSplitKSupported), so it is checked as k_batch == 1.
        if constexpr(kClusterSplitK)
        {
            KernelArgs kargs_c = kargs;
            kargs_c.k_batch    = 1;
            return BaseKernel::IsSupportedArgument(kargs_c);
        }
        else
        {
            return BaseKernel::IsSupportedArgument(kargs);
        }
    }

    /**
     * @brief Runs the shape checks of IsSupportedArgument: GetUnsupportedReason for a pipeline
     *        that checks problems itself (kPipelineChecks), else IsMxTdmShapeSupported and
     *        IsScaleViewSizeSupported.
     * @details Skips the split-K, pointer-alignment and device checks and the A, B, D and E size
     *          checks of UniversalGemmKernel::IsSupportedArgument. GetUnsupportedReason covers the
     *          pipeline's K-major scales, K tail and 2^31 offsets of A and B, and E's 2^31
     *          offsets; the generic MX TDM checks assume MN-major scale views.
     * @tparam AllowKTail Passed to IsMxTdmShapeSupported. The default, true, gives the checks of
     *                    IsSupportedArgument; false keeps the K checks for every configuration, as
     *                    MxGroupedGemmKernel::IsSupportedArgument requires (with kPipelineChecks:
     *                    K must be a multiple of KPerBlock).
     * @param kargs Kernel arguments; M, N, K, k_batch and the A, B and E strides are read.
     * @return true if the shape in kargs passes these checks.
     */
    template <bool AllowKTail = true>
    CK_TILE_HOST static bool IsTdmShapeSupported(const KernelArgs& kargs)
    {
        static_assert(BaseKernel::kIsTdmPipeline,
                      "MX GEMM: IsTdmShapeSupported applies to the TDM pipelines only.");
        static_assert(NumATensor == 1 && NumBTensor == 1,
                      "MX GEMM: the TDM pipelines take a single A and a single B tensor.");
        if constexpr(kPipelineChecks)
        {
            const char* why = GetUnsupportedReason(kargs);
            if(!why && !AllowKTail && kargs.K % TilePartitioner::KPerBlock)
                why = "K must be a multiple of KPerBlock";
            if(why && EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                CK_TILE_ERROR(BaseKernel::GetName(), ": ", why);
            return !why;
        }
        using ALayout = remove_cvref_t<std::tuple_element_t<0, AsLayout>>;
        using BLayout = remove_cvref_t<std::tuple_element_t<0, BsLayout>>;
        // IsMxTdmShapeSupported goes first, so a shape it rejects is logged with its own reason.
        return IsMxTdmShapeSupported<ADataType,
                                     BDataType,
                                     ALayout,
                                     BLayout,
                                     TilePartitioner::KPerBlock,
                                     BlockScaleSize,
                                     KXdlPackEff,
                                     AllowKTail>(
                   kargs.M, kargs.N, kargs.K, kargs.stride_As[0], kargs.stride_Bs[0]) &&
               IsScaleViewSizeSupported(kargs);
    }

    private:
    /**
     * @brief Whether the packed scale views of MakeScaleABlockWindow and MakeScaleBBlockWindow
     *        are smaller than 2^31 bytes.
     * @details The scales are read with buffer loads, which compute byte offsets in index_t, so
     *          the kernel keeps each scale view below 2^31 bytes, the limit
     *          UniversalGemmKernel::IsSupportedArgument applies to A, B, D and E but not to the
     *          scales. A scale view holds GetScalePacksK(K) int32 packs in each of its
     *          ceil(M / (MThreadPerXdl * MXdlPackEff)) * MThreadPerXdl rows (for B: N,
     *          NThreadPerXdl and NXdlPackEff); with MXdlPackEff and NXdlPackEff of 1 on the TDM
     *          pipelines, these are the M' (N') rows of IsMxTdmShapeSupported. A scale view can be
     *          larger than A (B): with a K tail, for an fp8_t B with K < 4, a column of B holds
     *          fewer than 4 bytes and its row of scales holds 4; and as N is rounded up to the
     *          warp tile, with 16-element scales, a 32-wide warp tile and N = 1, the B-scale view
     *          holds 2K bytes for a K-byte B (likewise for A and M). The A-scale view spans one M
     *          tile when RunGemm shifts the A-scale pointer to it (kOffsetPtrsByTileCoords), and
     *          all of M otherwise, as with cluster launch or a column-major A or C.
     * @param kargs Kernel arguments; M, N and K are read.
     * @return true if both scale views are smaller than 2^31 bytes.
     */
    CK_TILE_HOST static bool IsScaleViewSizeSupported(const KernelArgs& kargs)
    {
        // The byte size of a scale view: the rows and packs of its descriptor (see
        // MakeScaleABlockWindow), all in 64 bits, so that no rounding up or product overflows for
        // any M, N and K.
        constexpr long_index_t kScalePackK = BlockScaleSize * KXdlPackEff;
        constexpr long_index_t kScaleBytes = sizeof(remove_pointer_t<ScalePtrType>);
        const long_index_t packs_k =
            integer_divide_ceil(static_cast<long_index_t>(kargs.K), kScalePackK);
        const auto view_bytes = [&](index_t extent, index_t thread_per_xdl, index_t xdl_pack) {
            const long_index_t row_groups =
                integer_divide_ceil(static_cast<long_index_t>(extent),
                                    static_cast<long_index_t>(thread_per_xdl) * xdl_pack);
            return row_groups * thread_per_xdl * packs_k * kScaleBytes;
        };
        const auto reject = [](const char* operand, long_index_t bytes) {
            if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
            {
                CK_TILE_ERROR("MX GEMM with a TDM pipeline requires the packed ",
                              operand,
                              "-scale view to be smaller than 2^31 bytes, but it holds ",
                              bytes,
                              " bytes!");
            }
            return false;
        };
        constexpr long_index_t kSizeLimit = long_index_t{1} << 31;
        const long_index_t a_bytes =
            view_bytes(BaseKernel::ClampMToOffsettedTile(kargs.M, 0), MThreadPerXdl, MXdlPackEff);
        if(a_bytes >= kSizeLimit)
        {
            return reject("A", a_bytes);
        }
        const long_index_t b_bytes = view_bytes(kargs.N, NThreadPerXdl, NXdlPackEff);
        if(b_bytes >= kSizeLimit)
        {
            return reject("B", b_bytes);
        }
        return true;
    }

    /**
     * @brief The checks of cluster-fused split-K (kClusterSplitK) at k_batch > 1, on top of the
     *        split-K checks IsSupportedArgument applies to every MX split-K (a row-major A, K a
     *        multiple of WarpTile K * k_batch).
     * @details Rejects:
     *          - every k_batch > 1 in a build without cluster launch
     * (CK_TILE_ENABLE_CLUSTER_LAUNCH);
     *          - a k_batch the reduction does not take (IsClusterSplitKPieceCount): 2, 4, 8 or 16
     *            splits, with kclusterM * kclusterN * k_batch <= 16 (the splits of a tile are the
     *            z planes of its cluster, ClusterSize(k_batch)) and MPerBlock a multiple of
     *            k_batch times the waves;
     *          - splits that do not start on K tile boundaries: K must be a multiple of
     *            k_batch * KPerBlock (and pass the pipeline's K-split check, e.g. an even K tile
     *            count per split for the read-ahead K loop without kReadAheadAnyK);
     *          - a null workspace or one not aligned to 16 bytes; an M x N workspace slice of 2^31
     *            bytes or more;
     *          - an N or E stride that is not a whole number of 16-byte groups of C, or an E
     *            pointer not aligned to 16 bytes: the reduction stores C in 16-byte groups.
     */
    CK_TILE_HOST static bool IsClusterSplitKSupported(const KernelArgs& kargs)
    {
        static_assert(kClusterSplitK);
        const auto reject = [](const auto&... reason) {
            if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
            {
                CK_TILE_ERROR("MX GEMM cluster-fused split-K ", reason..., "!");
            }
            return false;
        };
        const auto aligned16 = [](const void* p) {
            return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
        };
        if constexpr(!CK_TILE_ENABLE_CLUSTER_LAUNCH)
        {
            // (the splits are the z planes of a cluster launch)
            return reject("requires cluster launch (CK_TILE_ENABLE_CLUSTER_LAUNCH)");
        }
        if(!IsClusterSplitKPieceCount(kargs.k_batch))
        {
            return reject(
                "requires k_batch 2, 4, 8 or 16, with kclusterM * kclusterN * k_batch <= ",
                kMaxClusterSize,
                " (the splits are the cluster's z) and MPerBlock a multiple of k_batch "
                "times the waves");
        }
        if(kargs.K % kargs.k_batch != 0 || (kargs.K / kargs.k_batch) % TilePartitioner::KPerBlock)
        {
            return reject("requires every split to start on a K tile boundary (K a multiple of "
                          "k_batch * KPerBlock = ",
                          kargs.k_batch * TilePartitioner::KPerBlock,
                          ")");
        }
        constexpr index_t kKStep = BlockGemmShape::WarpTile::at(number<2>{});
        if(!MxGemmPipeline::IsSupportedKSplit(kargs.K, kargs.k_batch, kKStep))
        {
            return reject("requires a K range per split the pipeline runs (read-ahead K loop "
                          "without kReadAheadAnyK: an even K tile count)");
        }
        if(kargs.workspace_ptr == nullptr || !aligned16(kargs.workspace_ptr))
        {
            return reject("requires a workspace (SetWorkSpacePointer) aligned to 16 bytes");
        }
        if(static_cast<long_index_t>(kargs.M) * kargs.N * sizeof(EDataType) >=
           (long_index_t{1} << 31))
        {
            return reject("requires M * N * sizeof(EDataType) < 2^31 bytes (a workspace slice)");
        }
        if(kargs.N % kClusterSplitKVec != 0 || kargs.stride_E % kClusterSplitKVec != 0 ||
           !aligned16(kargs.e_ptr))
        {
            return reject("requires N and the E stride to be multiples of ",
                          kClusterSplitKVec,
                          " elements and E aligned to 16 bytes");
        }
        return true;
    }

    public:
    template <typename KernelArgs>
    CK_TILE_DEVICE static auto
    MakeScaleABlockWindow(const std::array<ScalePtrType, NumATensor>& as_scale_ptr,
                          const KernelArgs& kargs,
                          index_t block_idx_m,
                          const index_t k_elem_offset = 0)
    {
        // IsScaleViewSizeSupported recomputes this view's lengths in 64 bits to bound its byte
        // size; change both together.
        const auto&& scale_packs_m = integer_divide_ceil(kargs.M, MThreadPerXdl * MXdlPackEff);
        const auto&& scale_packs_k = GetScalePacksK(kargs.K);

        // For split-K (k_batch > 1) advance the scale origin into this k_id's packed-K slice.
        const index_t k_scale_offset = k_elem_offset / BlockScaleSize / KXdlPackEff;

        // Unified coalesced scale layout for all block sizes: descriptor order
        // [packs_m, packs_k, MThreadPerXdl] (M-thread fastest) so consecutive lanes read
        // consecutive addresses. The host pre-shuffle writes scales in this order.
        const auto scale_a_naive_desc = make_naive_tensor_descriptor_packed(
            make_tuple(scale_packs_m, scale_packs_k, MThreadPerXdl));
        const auto scale_a_desc = transform_tensor_descriptor(
            scale_a_naive_desc,
            make_tuple(make_merge_transform(make_tuple(scale_packs_m, MThreadPerXdl)),
                       make_pass_through_transform(scale_packs_k)),
            make_tuple(sequence<0, 2>{}, sequence<1>{}),
            make_tuple(sequence<0>{}, sequence<1>{}));
        const auto& scale_a_tensor_view = generate_tuple(
            [&](auto i) {
                return make_tensor_view<address_space_enum::global>(as_scale_ptr[i], scale_a_desc);
            },
            number<NumATensor>{});

        // Pad the scale view so partial trailing tiles along M are handled safely (OOB scale
        // loads return zero, a finite scale, so with A also zero on the padded region the
        // contribution is zero). kPadK is statically disabled, so K never actually pads; see
        // GetScalePacksK for the scale reads past K on a K tail.
        const auto& scale_a_pad_view = generate_tuple(
            [&](auto i) {
                return pad_tensor_view(
                    scale_a_tensor_view[i],
                    make_tuple(number<TilePartitioner::MPerBlock / MXdlPackEff>{},
                               number<TilePartitioner::KPerBlock / BlockScaleSize / KXdlPackEff>{}),
                    sequence<kPadM, kPadK>{});
            },
            number<NumATensor>{});

        const auto& scale_a_block_window = generate_tuple(
            [&](auto i) {
                return make_tile_window(
                    scale_a_pad_view[i],
                    make_tuple(
                        number<TilePartitioner::MPerBlock / MXdlPackEff>{},
                        number<TilePartitioner::KPerBlock / (BlockScaleSize * KXdlPackEff)>{}),
                    {block_idx_m / MXdlPackEff, k_scale_offset});
            },
            number<NumATensor>{});

        return scale_a_block_window;
    }

    template <typename KernelArgs>
    CK_TILE_DEVICE static auto
    MakeScaleBBlockWindow(const std::array<ScalePtrType, NumBTensor>& bs_scale_ptr,
                          const KernelArgs& kargs,
                          index_t block_idx_n,
                          const index_t k_elem_offset = 0)
    {
        // IsScaleViewSizeSupported recomputes this view's lengths in 64 bits to bound its byte
        // size; change both together.
        const auto&& scale_packs_n = integer_divide_ceil(kargs.N, NThreadPerXdl * NXdlPackEff);
        const auto&& scale_packs_k = GetScalePacksK(kargs.K);

        // For split-K (k_batch > 1) advance the scale origin into this k_id's packed-K slice.
        const index_t k_scale_offset = k_elem_offset / BlockScaleSize / KXdlPackEff;

        const auto scale_b_naive_desc = make_naive_tensor_descriptor_packed(
            make_tuple(scale_packs_n, scale_packs_k, NThreadPerXdl));
        const auto scale_b_desc = transform_tensor_descriptor(
            scale_b_naive_desc,
            make_tuple(make_merge_transform(make_tuple(scale_packs_n, NThreadPerXdl)),
                       make_pass_through_transform(scale_packs_k)),
            make_tuple(sequence<0, 2>{}, sequence<1>{}),
            make_tuple(sequence<0>{}, sequence<1>{}));
        const auto& scale_b_tensor_view = generate_tuple(
            [&](auto i) {
                return make_tensor_view<address_space_enum::global>(bs_scale_ptr[i], scale_b_desc);
            },
            number<NumBTensor>{});

        // Pad the scale view so partial trailing tiles along N are handled safely (OOB scale
        // loads return zero, a finite scale, so with B also zero on the padded region the
        // contribution is zero). kPadK is statically disabled, so K never actually pads; see
        // GetScalePacksK for the scale reads past K on a K tail.
        const auto& scale_b_pad_view = generate_tuple(
            [&](auto i) {
                return pad_tensor_view(
                    scale_b_tensor_view[i],
                    make_tuple(number<TilePartitioner::NPerBlock / NXdlPackEff>{},
                               number<TilePartitioner::KPerBlock / BlockScaleSize / KXdlPackEff>{}),
                    sequence<kPadN, kPadK>{});
            },
            number<NumBTensor>{});

        const auto& scale_b_block_window = generate_tuple(
            [&](auto i) {
                return make_tile_window(
                    scale_b_pad_view[i],
                    make_tuple(
                        number<TilePartitioner::NPerBlock / NXdlPackEff>{},
                        number<TilePartitioner::KPerBlock / (BlockScaleSize * KXdlPackEff)>{}),
                    {block_idx_n / NXdlPackEff, k_scale_offset});
            },
            number<NumBTensor>{});
        return scale_b_block_window;
    }

    CK_TILE_DEVICE static auto
    MakeBFlatBlockWindows(const std::array<const BDataType*, NumBTensor>& bs_ptr,
                          const KernelArgs& kargs,
                          const index_t i_n,
                          const index_t k_elem_offset = 0)
    {
        static_assert(NumBTensor == 1, "MX GEMM preshuffle currently supports one B tensor");

        constexpr index_t kKPerBlock    = MxGemmPipeline::kKPerBlock;
        constexpr index_t kNWarpTile    = BlockGemmShape::WarpTile::at(I1);
        constexpr index_t flatKPerBlock = kKPerBlock * kNWarpTile;
        const index_t kFlatKBlocks      = kargs.K / kKPerBlock;
        const index_t kFlatN            = kargs.N / kNWarpTile;

        const index_t k_flat_offset = (k_elem_offset / kKPerBlock) * flatKPerBlock;

        auto b_flat_tensor_view = [&]() {
            static_assert(flatKPerBlock % MxGemmPipeline::GetVectorSizeB() == 0,
                          "wrong! vector size for preshuffled B tensor");
            auto naive_desc = make_naive_tensor_descriptor_packed(
                make_tuple(kFlatN, kFlatKBlocks, number<flatKPerBlock>{}));
            auto desc = transform_tensor_descriptor(
                naive_desc,
                make_tuple(make_pass_through_transform(kFlatN),
                           make_merge_transform_v3_division_mod(
                               make_tuple(kFlatKBlocks, number<flatKPerBlock>{}))),
                make_tuple(sequence<0>{}, sequence<1, 2>{}),
                make_tuple(sequence<0>{}, sequence<1>{}));
            return make_tensor_view<address_space_enum::global>(bs_ptr[number<0>{}], desc);
        }();

        return generate_tuple(
            [&](auto) {
                return make_tile_window(b_flat_tensor_view,
                                        make_tuple(number<MxGemmPipeline::flatNPerWarp>{},
                                                   number<MxGemmPipeline::flatKPerWarp>{}),
                                        {static_cast<int>(i_n / BlockGemmShape::WarpTile::at(I1)),
                                         static_cast<int>(k_flat_offset)});
            },
            number<NumBTensor>{});
    }

    /// K-major scales, [ceil(K / 128)][MN] int32 packs, as the (packs, MN) view of the tile at
    /// block_idx: one pack holds the four E8M0 scales of 128 K. MN is the contiguous dimension,
    /// last, as the TDM loads the view.
    template <index_t TileMN, std::size_t NumTensor>
    CK_TILE_DEVICE static auto
    MakeKMajorScaleBlockWindow(const std::array<ScalePtrType, NumTensor>& scale_ptr,
                               const index_t mn,
                               const index_t K,
                               const index_t block_idx)
    {
        const auto desc =
            make_naive_tensor_descriptor(make_tuple(GetScalePacksK(K), mn), make_tuple(mn, 1));
        return generate_tuple(
            [&](auto i) {
                return make_tile_window(
                    make_tensor_view<address_space_enum::global>(scale_ptr[i], desc),
                    make_tuple(
                        number<TilePartitioner::KPerBlock / (BlockScaleSize * KXdlPackEff)>{},
                        number<TileMN>{}),
                    {0, block_idx});
            },
            number<static_cast<index_t>(NumTensor)>{});
    }

    // ---- cluster-fused split-K (kClusterSplitK) -------------------------------------------------

    /// The most workgroups in a cluster.
    static constexpr index_t kMaxClusterSize = 16;
    /// Elements of C per 16-byte group, the reduction's unit of loads and stores.
    static constexpr index_t kClusterSplitKVec = 16 / static_cast<index_t>(sizeof(EDataType));

    /// Whether cluster-fused split-K takes `pieces` = k_batch splits: 2, 4, 8 or 16, each
    /// reducing MPerBlock / pieces rows of the tile (a whole number of rows per wave for the TDM
    /// boxes), with kclusterM * kclusterN * pieces workgroups per cluster, at most
    /// kMaxClusterSize. (That the staged tile and pieces - 1 row bands fit the LDS is checked at
    /// compile time, in the device pass.)
    CK_TILE_HOST_DEVICE static constexpr bool IsClusterSplitKPieceCount(index_t pieces)
    {
        constexpr index_t kPlane = BlockGemmShape::kclusterM * BlockGemmShape::kclusterN;
        if(pieces != 2 && pieces != 4 && pieces != 8 && pieces != 16)
            return false;
        return TilePartitioner::MPerBlock % (pieces * BlockGemmShape::NumWarps) == 0 &&
               pieces * kPlane <= kMaxClusterSize;
    }

    private:
    /**
     * @brief Cluster-fused split-K with kPieces = k_batch splits: sums this split's partial tile
     *        with the other splits' into rows [i_m + z * kR, i_m + (z + 1) * kR) of C, where
     *        z = blockIdx.z is the split and kR = MPerBlock / kPieces.
     * @details 1. The partial tile goes to LDS, dense row-major (as the TDM epilogue stages C),
     *             and TDM stores its row bands q != z into this split's workspace slice, an M x N
     *             row-major C at workspace + z * M * N.
     *          2. A cluster barrier, between a cluster-scope release and acquire, orders those
     *             stores before every split's loads: a tile's splits are one cluster's z planes.
     *          3. TDM loads band z of the tile from the other kPieces - 1 slices into LDS after
     *             the staged tile; every thread sums 16-byte groups of the band, its own partial
     *             from LDS, in fp32, and stores them into C. A tile inside M x N stores without
     *             bounds checks; the TDM loads and stores clip a partial tile to M x N.
     */
    template <index_t kPieces, typename CBlockTile>
    CK_TILE_DEVICE static void ClusterSplitKReduce(const CBlockTile& c_block_tile,
                                                   void* smem_ptr,
                                                   const KernelArgs& kargs,
                                                   EDataType* e_ptr,
                                                   const index_t i_m,
                                                   const index_t i_n)
    {
        constexpr index_t kM     = TilePartitioner::MPerBlock;
        constexpr index_t kN     = TilePartitioner::NPerBlock;
        constexpr index_t kBlock = BlockGemmShape::NumWarps * get_warp_size();
        constexpr index_t kR     = kM / kPieces;      // rows of C this split reduces
        constexpr index_t kV     = kClusterSplitKVec; // elements per 16-byte group
        constexpr index_t kQ     = kN / kV;           // 16-byte groups per row
        constexpr index_t kIters = integer_divide_ceil(kR * kQ, kBlock);
        static_assert(IsClusterSplitKPieceCount(kPieces), "cluster split-K: unsupported pieces");
#if defined(__gfx125__) // (the host pass cannot size the pipeline's LDS)
        static_assert((kM * kN + (kPieces - 1) * kR * kN) * sizeof(EDataType) <= GetSmemSize(),
                      "cluster split-K: the staged tile and the other splits' row bands must fit "
                      "the kernel's LDS");
#endif
        static_assert(kN % kV == 0, "cluster split-K: whole 16-byte groups per tile row");
        using VecE = array<EDataType, kV>;
        static_assert(sizeof(VecE) == sizeof(int32x4_t), "cluster split-K: 16-byte groups of C");

        const index_t M          = kargs.M;
        const index_t N          = kargs.N;
        const index_t piece      = amd_wave_read_first_lane(static_cast<index_t>(blockIdx.z));
        EDataType* const ws      = static_cast<EDataType*>(kargs.workspace_ptr);
        const long_index_t slice = static_cast<long_index_t>(M) * N;
        const auto slice_view    = [&](index_t s) {
            return make_naive_tensor_view<address_space_enum::global>(
                ws + s * slice, make_tuple(M, N), make_tuple(N, 1), number<1>{}, number<1>{});
        };
        constexpr auto band_distr = impl::tdm_wave_linear_distr<kBlock, kR, kN>();
        const TDMConfig tdm_config{};

        // 1. The partial tile to LDS; the other splits' bands of it to this split's slice.
        EDataType* const own = static_cast<EDataType*>(smem_ptr);
        auto own_view        = impl::tdm_row_major_lds_view<EDataType, kM, kN>(smem_ptr);
        auto own_in          = make_tile_window(own_view,
                                       make_tuple(number<kM>{}, number<kN>{}),
                                                {0, 0},
                                       c_block_tile.get_tile_distribution());
        s_wait_tensorcnt_barrier<0, 0>(); // the pipeline is done with the LDS
        {
            auto acc = c_block_tile;
            EpiloguePipeline{}.cast_lds_tile(acc, own_in);
        }
        block_sync_lds();
        {
            const auto own_slice = slice_view(piece);
            static_for<0, kPieces, 1>{}([&](auto q) {
                if(q.value == piece)
                    return;
                auto src = make_tile_window(own_view,
                                            make_tuple(number<kR>{}, number<kN>{}),
                                            {q.value * kR, 0},
                                            band_distr);
                auto dst = make_tile_window(
                    own_slice, make_tuple(number<kR>{}, number<kN>{}), {i_m + q.value * kR, i_n});
                store_tile_tdm(tdm_config, dst, src);
            });
        }
        s_wait_tensorcnt<0>();

        // 2. Every split of the tile is in this cluster.
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "cluster");
        cluster_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "cluster");

        // 3. Band `piece` of the other splits' partials into LDS slots after the staged tile.
        EDataType* const slots   = own + kM * kN;
        const index_t r0         = piece * kR;
        constexpr auto slot_desc = make_naive_tensor_descriptor(
            make_tuple(number<kR>{}, number<kN>{}), make_tuple(number<kN>{}, number<1>{}));
        static_for<0, kPieces - 1, 1>{}([&](auto o) {
            const index_t s = o.value < piece ? o.value : o.value + 1; // the o-th other split
            auto dst        = make_tile_window(
                make_tensor_view<address_space_enum::lds>(slots + o.value * kR * kN, slot_desc),
                make_tuple(number<kR>{}, number<kN>{}),
                {0, 0});
            auto src = make_tile_window(
                slice_view(s), make_tuple(number<kR>{}, number<kN>{}), {i_m + r0, i_n}, band_distr);
            load_tile_tdm(tdm_config, dst, src);
        });
        s_wait_tensorcnt_barrier<0>();

        const auto lds16 = [](const EDataType* p) {
            return bit_cast<VecE>(*static_cast<const int32x4_t*>(__builtin_assume_aligned(p, 16)));
        };
        const index_t tid      = static_cast<index_t>(get_thread_id());
        const index_t stride_e = kargs.stride_E;
        // Every LDS read of a group is issued before its sums; kChecked stores only inside M x N.
        const auto reduce = [&](auto checked) {
            constexpr bool kChecked = decltype(checked)::value;
            static_for<0, kIters, 1>{}([&](auto it) {
                const index_t i = tid + it.value * kBlock;
                if constexpr((kR * kQ) % kBlock != 0)
                {
                    if(i >= kR * kQ)
                        return;
                }
                const index_t rr = i / kQ;
                const index_t q  = i % kQ;
                VecE v[kPieces];
                v[0] = lds16(own + (r0 + rr) * kN + q * kV);
                static_for<1, kPieces, 1>{}([&](auto sl) {
                    v[sl.value] = lds16(slots + ((sl.value - 1) * kR + rr) * kN + q * kV);
                });
                VecE out;
                static_for<0, kV, 1>{}([&](auto j) {
                    float sum = type_convert<float>(v[0][j]);
                    static_for<1, kPieces, 1>{}(
                        [&](auto sl) { sum += type_convert<float>(v[sl.value][j]); });
                    out[j] = type_convert<EDataType>(sum);
                });
                const index_t m = i_m + r0 + rr;
                const index_t n = i_n + q * kV;
                if constexpr(kChecked)
                {
                    if(m >= M || n >= N)
                        return;
                }
                *static_cast<int32x4_t*>(__builtin_assume_aligned(
                    e_ptr + static_cast<long_index_t>(m) * stride_e + n, 16)) =
                    bit_cast<int32x4_t>(out);
            });
        };
        if(i_m + kM <= M && i_n + kN <= N)
            reduce(bool_constant<false>{});
        else
            reduce(bool_constant<true>{});
    }

    /// Cluster-fused split-K: the reduction for kargs.k_batch splits (one of the piece counts
    /// IsSupportedArgument accepts for this cluster).
    template <typename CBlockTile>
    CK_TILE_DEVICE static void RunClusterSplitKReduce(const CBlockTile& c_block_tile,
                                                      void* smem_ptr,
                                                      const KernelArgs& kargs,
                                                      EDataType* e_ptr,
                                                      const index_t i_m,
                                                      const index_t i_n)
    {
        bool done = false;
        static_for<1, 5, 1>{}([&](auto lg) {
            constexpr index_t kPieces = index_t{1} << lg.value;
            if constexpr(IsClusterSplitKPieceCount(kPieces))
            {
                if(!done && kargs.k_batch == kPieces)
                {
                    ClusterSplitKReduce<kPieces>(c_block_tile, smem_ptr, kargs, e_ptr, i_m, i_n);
                    done = true;
                }
            }
        });
        if(!done)
            __builtin_trap(); // rejected on the host (IsClusterSplitKSupported)
    }

    public:
    template <memory_operation_enum DstInMemOp>
    CK_TILE_DEVICE static void RunGemm(const std::array<const ADataType*, NumATensor>& as_ptr,
                                       const std::array<const BDataType*, NumBTensor>& bs_ptr,
                                       const std::array<const void*, NumDTensor>& ds_ptr,
                                       EDataType* e_ptr,
                                       void* smem_ptr,
                                       KernelArgs kargs,
                                       const SplitKBatchOffset& splitk_batch_offset,
                                       const index_t block_idx_m,
                                       const index_t block_idx_n,
                                       const index_t k_elem_offset = 0)
    {
        std::array<ScalePtrType, NumATensor> as_scale_ptr;
        std::array<const ADataType*, NumATensor> as_ptr_;
        index_t block_idx_m_;

        if constexpr(kOffsetPtrsByTileCoords)
        {
            static_for<0, NumATensor, 1>{}([&](auto i) {
                as_ptr_[i] = as_ptr[i] + static_cast<std::ptrdiff_t>(block_idx_m) *
                                             kargs.stride_As[i] / APackedSize;
            });
            e_ptr += static_cast<std::ptrdiff_t>(block_idx_m) * kargs.stride_E;
            static_for<0, NumATensor, 1>{}([&](auto i) {
                as_scale_ptr[i] = reinterpret_cast<ScalePtrType>(kargs.as_scale_ptr[i]) +
                                  static_cast<std::ptrdiff_t>(block_idx_m / MXdlPackEff) *
                                      GetScalePacksKRowStride(kargs.K);
            });

            kargs.M      = BaseKernel::ClampMToOffsettedTile(kargs.M, block_idx_m);
            block_idx_m_ = 0;
        }
        else
        {
            static_for<0, NumATensor, 1>{}([&](auto i) {
                as_scale_ptr[i] = reinterpret_cast<ScalePtrType>(kargs.as_scale_ptr[i]);
            });
            static_for<0, NumATensor, 1>{}([&](auto i) { as_ptr_[i] = as_ptr[i]; });
            block_idx_m_ = block_idx_m;
        }

        std::array<ScalePtrType, NumBTensor> bs_scale_ptr;
        static_for<0, NumBTensor, 1>{}([&](auto i) {
            bs_scale_ptr[i] = reinterpret_cast<ScalePtrType>(kargs.bs_scale_ptr[i]);
        });
        // bs_ptr_, kargs_b_ and block_idx_n_b_ describe B after the N shift and go together:
        // kargs_b_.N spans one N tile, while kargs.N keeps all of N for C.
        [[maybe_unused]] std::array<const BDataType*, NumBTensor> bs_ptr_;
        [[maybe_unused]] KernelArgs kargs_b_ = kargs;
        [[maybe_unused]] index_t block_idx_n_b_;

        if constexpr(kOffsetBPtrsByTileCoords)
        {
            static_for<0, NumBTensor, 1>{}([&](auto i) {
                bs_ptr_[i] = bs_ptr[i] + static_cast<std::ptrdiff_t>(block_idx_n) *
                                             kargs.stride_Bs[i] / BPackedSize;
                bs_scale_ptr[i] += static_cast<std::ptrdiff_t>(block_idx_n / NXdlPackEff) *
                                   GetScalePacksKRowStride(kargs.K);
            });
            kargs_b_.N     = BaseKernel::ClampNToOffsettedTile(kargs.N, block_idx_n);
            block_idx_n_b_ = 0;
        }
        else
        {
            static_for<0, NumBTensor, 1>{}([&](auto i) { bs_ptr_[i] = bs_ptr[i]; });
            block_idx_n_b_ = block_idx_n;
        }

        // cluster launch pads grid to cluster boundaries; skip out-of-bound blocks. The 2D
        // partitioner's grid is exact (its pipeline rejects a grid the cluster does not divide).
        if constexpr(BaseKernel::ClusterLaunch && !BaseKernel::kPartitionerGrid2D)
        {
            if(block_idx_m_ >= kargs.M || block_idx_n >= kargs.N)
                return;
        }

        // The preshuffle A async-load (MakeMX_AAsyncLoadBytesDramWindow) rebuilds the A
        // view with a packed descriptor, i.e. it assumes the leading (M) stride equals
        // the view's K extent. That only holds when the extent equals stride_A, which is
        // the case for k_batch == 1 (splitted_k == K) but NOT for split-K (splitted_k < K):
        // a packed extent of splitted_k would stride M by splitted_k instead of stride_A
        // and read the wrong rows (only row 0 lands correctly). Use the full K extent so
        // the packed M stride matches stride_A. The as_ptr K-offset already selects this
        // k_id's slice and num_loop bounds the blocks read, so reads stay within
        // [as_k_split_offset, as_k_split_offset + splitted_k) <= K (in-allocation).
        const auto& as_block_window = [&]() {
            if constexpr(MxGemmPipeline::Preshuffle)
            {
                return BaseKernel::MakeABlockWindows(as_ptr_, kargs, kargs.K, block_idx_m_);
            }
            else
            {
                return BaseKernel::MakeABlockWindows(
                    as_ptr_, kargs, splitk_batch_offset.splitted_k, block_idx_m_);
            }
        }();
        const auto& bs_block_window = [&]() {
            if constexpr(MxGemmPipeline::Preshuffle)
            {
                return MakeBFlatBlockWindows(bs_ptr, kargs, block_idx_n, k_elem_offset);
            }
            else
            {
                return BaseKernel::MakeBBlockWindows(
                    bs_ptr_, kargs_b_, splitk_batch_offset.splitted_k, block_idx_n_b_);
            }
        }();
        const auto& ds_block_window =
            BaseKernel::MakeDBlockWindows(ds_ptr, kargs, block_idx_m_, block_idx_n);

        // Create scale block windows. For split-K (k_batch > 1), k_elem_offset advances the
        // scale origin into the correct packed-K slice for this k_id; otherwise it is zero.
        const auto& scale_a_block_window = [&]() {
            if constexpr(kKMajorScales)
                return MakeKMajorScaleBlockWindow<TilePartitioner::MPerBlock>(
                    as_scale_ptr, kargs.M, kargs.K, block_idx_m_);
            else
                return MakeScaleABlockWindow(as_scale_ptr, kargs, block_idx_m_, k_elem_offset);
        }();
        const auto& scale_b_block_window = [&]() {
            if constexpr(kKMajorScales)
                return MakeKMajorScaleBlockWindow<TilePartitioner::NPerBlock>(
                    bs_scale_ptr, kargs.N, kargs.K, block_idx_n);
            else
                return MakeScaleBBlockWindow(bs_scale_ptr, kargs_b_, block_idx_n_b_, k_elem_offset);
        }();

        const index_t num_loop =
            amd_wave_read_first_lane(TilePartitioner::GetLoopNum(splitk_batch_offset.splitted_k));

        const auto& c_block_tile = MxGemmPipeline{}.template operator()(as_block_window,
                                                                        AElementWise{},
                                                                        bs_block_window,
                                                                        BElementWise{},
                                                                        scale_a_block_window,
                                                                        scale_b_block_window,
                                                                        num_loop,
                                                                        smem_ptr);

        // Cluster-fused split-K: the splits sum their partial tiles into C themselves.
        if constexpr(kClusterSplitK)
        {
            if(kargs.k_batch > 1)
            {
                RunClusterSplitKReduce(
                    c_block_tile, smem_ptr, kargs, e_ptr, block_idx_m_, block_idx_n);
                return;
            }
        }

        // Dispatch epilogue: when k_batch > 1 each split accumulates a partial result into
        // the same C tile, so we need atomic add (universal_gemm_kernel pattern). The
        // fp16/bf16 even-vector-size precondition is captured once in kSplitKAtomicAddSupported
        // and also rejected up front in IsSupportedArgument.
        // if(k_batch == 1)
        auto c_block_window = BaseKernel::template MakeCBlockWindows<DstInMemOp>(
            e_ptr, kargs, block_idx_m_, block_idx_n);
        EpiloguePipeline{}(c_block_window, c_block_tile, ds_block_window, smem_ptr);
    }

    CK_TILE_DEVICE static void RunGemm(const std::array<const ADataType*, NumATensor>& as_ptr,
                                       const std::array<const BDataType*, NumBTensor>& bs_ptr,
                                       const std::array<const void*, NumDTensor>& ds_ptr,
                                       EDataType* e_ptr,
                                       void* smem_ptr,
                                       const KernelArgs& kargs,
                                       const SplitKBatchOffset& splitk_batch_offset,
                                       const index_t block_idx_m,
                                       const index_t block_idx_n)
    {
        if(!BaseKernel::kPipelineSupportsSplitK || kargs.k_batch == 1)
        {
            RunGemm<memory_operation_enum::set>(as_ptr,
                                                bs_ptr,
                                                ds_ptr,
                                                e_ptr,
                                                smem_ptr,
                                                kargs,
                                                splitk_batch_offset,
                                                block_idx_m,
                                                block_idx_n);
        }
        else if constexpr(kClusterSplitK)
        {
            // The splits must be the cluster's z planes (ClusterSize(k_batch)): any other launch
            // would leave the exchange unordered and the multicast masks pointing elsewhere.
            if(static_cast<index_t>(get_cluster_workgroup_max_id_z()) + 1 != kargs.k_batch)
                __builtin_trap();
            const index_t k_elem_offset =
                amd_wave_read_first_lane(splitk_batch_offset.as_k_split_offset[number<0>{}]);
            RunGemm<memory_operation_enum::set>(as_ptr,
                                                bs_ptr,
                                                ds_ptr,
                                                e_ptr,
                                                smem_ptr,
                                                kargs,
                                                splitk_batch_offset,
                                                block_idx_m,
                                                block_idx_n,
                                                k_elem_offset);
        }
        else if constexpr(kSplitKAtomicAddSupported)
        {
            // This k_id's logical K-element start. For row-major A, as_k_split_offset[0] is exactly
            // that offset, so reuse it rather than recomputing the split formula; the packed-scale
            // and flat-B K offsets are derived from it. Split-K with non-row-major A is rejected in
            // IsSupportedArgument; for k_batch == 1 this value is 0 and unused for any layout.
            const index_t k_elem_offset =
                amd_wave_read_first_lane(splitk_batch_offset.as_k_split_offset[number<0>{}]);
            RunGemm<memory_operation_enum::atomic_add>(as_ptr,
                                                       bs_ptr,
                                                       ds_ptr,
                                                       e_ptr,
                                                       smem_ptr,
                                                       kargs,
                                                       splitk_batch_offset,
                                                       block_idx_m,
                                                       block_idx_n,
                                                       k_elem_offset);
        }
    }
};

} // namespace ck_tile
