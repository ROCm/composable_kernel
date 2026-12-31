// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <iostream>
#include <string>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/common.hpp"
#include "ck_tile/ops/epilogue/tdm_epilogue.hpp"
#include "ck_tile/host/concat.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/host/stream_utils.hpp"
#include "ck_tile/core/utility/env.hpp"
#include "ck_tile/core/utility/type_traits.hpp"
#include "ck_tile/core/utility/persistent_async_input_scheduler.hpp"
#include "ck_tile/core/arch/workgroup_barrier.hpp"
#include "ck_tile/core/arch/amd_tdm_descriptor.hpp"
#include "ck_tile/ops/gemm/kernel/wavelet_utils.hpp"
#include "ck_tile/ops/gemm/pipeline/tile_gemm_traits.hpp"

namespace ck_tile {

/// @brief The Universal GEMM kernel host arguments.
///
/// @par Overview
///      This structure is passed to @ref UniversalGemmKernel "UniversalGemmKernel" when creating
///      kernel arguments object. It contain all necessary information required to build proper
///      kernel argument and launch kernel on GPU. This structure defines the GEMM problem
///      configuration by stating all required information like M,N,K sizes and respective strides.
///      NumATensor describes the number of A tensors. The minimum number of tensors is 1(required).
///      NumBTensor describes the number of B tensors. The minimum number of tensors is 1(required).
///      NumDTensor describes the number of D tensors. The minimum number of tensors is 0(not
///      required).
template <index_t NumATensor = 1, index_t NumBTensor = 1, index_t NumDTensor = 0>
struct UniversalGemmHostArgs
{
    CK_TILE_HOST UniversalGemmHostArgs(
        const std::array<const void*, NumATensor>& as_ptr_,
        const std::array<const void*, NumBTensor>& bs_ptr_,
        const std::array<const void*, NumDTensor>& ds_ptr_,
        [[clang::lifetimebound]] void* e_ptr_,
        index_t k_batch_,
        index_t M_,
        index_t N_,
        index_t K_,
        const std::array<index_t, NumATensor>& stride_As_,
        const std::array<index_t, NumBTensor>& stride_Bs_,
        const std::array<index_t, NumDTensor>& stride_Ds_,
        index_t stride_E_,
        PersistentAsyncInputScheduler async_input_scheduler_ = PersistentAsyncInputScheduler{})
        : as_ptr(as_ptr_),
          bs_ptr(bs_ptr_),
          ds_ptr(ds_ptr_),
          e_ptr(e_ptr_),
          M(M_),
          N(N_),
          K(K_),
          stride_As(stride_As_),
          stride_Bs(stride_Bs_),
          stride_Ds(stride_Ds_),
          stride_E(stride_E_),
          k_batch(k_batch_),
          async_input_scheduler(async_input_scheduler_)
    {
    }

    const std::array<const void*, NumATensor> as_ptr;
    const std::array<const void*, NumBTensor> bs_ptr;
    const std::array<const void*, NumDTensor> ds_ptr;
    union
    {
        void* e_ptr;
        void* c_ptr;
    };
    index_t M;
    index_t N;
    index_t K;
    const std::array<index_t, NumATensor> stride_As;
    const std::array<index_t, NumBTensor> stride_Bs;
    const std::array<index_t, NumDTensor> stride_Ds;
    union
    {
        index_t stride_E;
        index_t stride_C;
    };

    index_t k_batch;
    PersistentAsyncInputScheduler async_input_scheduler;
};

/// @brief The GEMM kernel device arguments.
template <index_t NumATensor = 1, index_t NumBTensor = 1, index_t NumDTensor = 0>
struct UniversalGemmKernelArgs
{
    /// @brief The As input tensor's pointer to device memory.
    const std::array<const void*, NumATensor> as_ptr;
    /// @brief The Bs input tensor's pointer to device memory.
    const std::array<const void*, NumBTensor> bs_ptr;
    /// @brief The Ds input tensor's pointer to device memory.
    const std::array<const void*, NumDTensor> ds_ptr;
    /// @brief The E output tensor's pointer to device memory.
    void* e_ptr;
    /// @brief GEMM's M dimension size.
    index_t M;
    /// @brief GEMM's N dimension size.
    index_t N;
    /// @brief GEMM's K dimension size.
    index_t K;
    /// @brief The distance between consecutive elements of non-contiguous dimension
    ///        (in memory) of As tensor.
    std::array<index_t, NumATensor> stride_As;
    /// @brief The distance between consecutive elements of non-contiguous dimension
    ///        (in memory) of Bs tensor.
    std::array<index_t, NumBTensor> stride_Bs;
    /// @brief The distance between consecutive elements of non-contiguous dimension
    ///        (in memory) of Ds tensor.
    std::array<index_t, NumDTensor> stride_Ds;
    /// @brief The distance between consecutive elements of non-contiguous dimension
    ///        (in memory) of E tensor.
    index_t stride_E;
    index_t k_batch;
    /// @brief Persistent async input scheduler for chunk-based tile scheduling.
    PersistentAsyncInputScheduler async_input_scheduler = {};
};

/// @brief The Universal GEMM kernel template.
///
/// @paragraph Overview Overview
///            This class provides the generic matrix multiplication kernel template. By semantic
///            division of GEMM algorithm into following parts we achieve flexible, versatile
///            and robust kernel implementation.
///
///            @li @b Prolog - The start of GEMM kernel implementation in @ref operator()
///                function call operator" which determines the work scope of each workgroup.
///            @li @b GemmPipeline - The core part @a "heart" of matrix multiplication algorithm.
///                This is the place where each workgroup is loading data from global memory and
///                carrying out dot products.
///            @li @b Epilogue - The @a "final" part of matrix multiplication implementation
///                 responsible for storing results to global memory. This is also the place where
///                 any additional operator fusion may take place.
///
///            Additionally both @ref GemmPipeline_ "GemmPipeline" and @ref EpiloguePipeline_
///            "EpiloguePipeline" are parameterized with so called @a Policy which determines all
///            internal details of those functional parts. You can think of it like both gemm and
///            epilogue pipelines provides the control-flow logic controlled by policies. Moreover
///            the policy is responsible for definition of all necessary data layouts and thread's
///            work distribution.
///
/// @tparam TilePartitioner_    The type of class providing mapping of workgroup index into the
///                             output data tile to be calculated. It determines the workgroup to
///                             data relationship (or in other words - which data would be
///                             processed and calculated by which workgroup).
/// @tparam GemmPipeline_       The type of class which provides the core part of matrix
///                             multiplication. This class should provide implementation of data
///                             loading from global memory and performing block-wise matrix
///                             multiplication. You can think of it as a work done by single
///                             workgroup point of view.
/// @tparam EpiloguePipeline_   The type of class providing the final part of matrix
///                             multiplication implementation. It is responsible for storing
///                             results calculated by @ref GemmPipeline_ "GemmPipeline" to
///                             the output E tensor in global memory.
template <typename TilePartitioner_,
          typename GemmPipeline_,
          typename EpiloguePipeline_,
          typename Derived_ = void>
struct UniversalGemmKernel
{
    using TilePartitioner  = remove_cvref_t<TilePartitioner_>;
    using GemmPipeline     = remove_cvref_t<GemmPipeline_>;
    using EpiloguePipeline = remove_cvref_t<EpiloguePipeline_>;

    using SelfType = std::conditional_t<std::is_void_v<Derived_>, UniversalGemmKernel, Derived_>;

    static constexpr bool ADataTypeIsTuple =
        is_detected<is_tuple, typename GemmPipeline::AsDataType>::value;
    static constexpr bool BDataTypeIsTuple =
        is_detected<is_tuple, typename GemmPipeline::BsDataType>::value;
    static constexpr bool DDataTypeIsTuple =
        is_detected<is_tuple, typename EpiloguePipeline::DsDataType>::value;
    static constexpr bool ALayoutIsTuple =
        is_detected<is_tuple, typename GemmPipeline::AsLayout>::value;
    static constexpr bool BLayoutIsTuple =
        is_detected<is_tuple, typename GemmPipeline::BsLayout>::value;
    static constexpr bool DLayoutIsTuple =
        is_detected<is_tuple, typename EpiloguePipeline::DsLayout>::value;

    using AsLayout = std::conditional_t<ALayoutIsTuple,
                                        remove_cvref_t<typename GemmPipeline::AsLayout>,
                                        remove_cvref_t<tuple<typename GemmPipeline::ALayout>>>;
    using BsLayout = std::conditional_t<BLayoutIsTuple,
                                        remove_cvref_t<typename GemmPipeline::BsLayout>,
                                        remove_cvref_t<tuple<typename GemmPipeline::BLayout>>>;

    using DsLayout = std::conditional_t<DLayoutIsTuple,
                                        remove_cvref_t<typename EpiloguePipeline::DsLayout>,
                                        remove_cvref_t<tuple<typename EpiloguePipeline::DsLayout>>>;

    using AsDataType = std::conditional_t<ADataTypeIsTuple,
                                          remove_cvref_t<typename GemmPipeline::AsDataType>,
                                          remove_cvref_t<tuple<typename GemmPipeline::ADataType>>>;

    using BsDataType = std::conditional_t<BDataTypeIsTuple,
                                          remove_cvref_t<typename GemmPipeline::BsDataType>,
                                          remove_cvref_t<tuple<typename GemmPipeline::BDataType>>>;

    using DsDataType =
        std::conditional_t<DDataTypeIsTuple,
                           remove_cvref_t<typename EpiloguePipeline::DsDataType>,
                           remove_cvref_t<tuple<typename EpiloguePipeline::DsDataType>>>;

    using CLayout   = remove_cvref_t<typename GemmPipeline::CLayout>;
    using EDataType = remove_cvref_t<typename EpiloguePipeline::ODataType>;

    using AElementWise = remove_cvref_t<typename GemmPipeline::AElementWise>;
    using BElementWise = remove_cvref_t<typename GemmPipeline::BElementWise>;

    /**
     * @brief Whether this epilogue can accumulate C across k_batch splits.
     *
     * With k_batch > 1 every split atomically adds into the same C tile. An epilogue that stores
     * without honouring the atomic_add memory operation (e.g. TdmEpilogue) declares
     * `SupportsSplitK = false`, whatever its output type: each split would replace C with its own
     * partial sum. Otherwise the atomic store needs a vector width it can express: a
     * half-precision epilogue with an odd GetVectorSizeC() has no such path and emits no store at
     * all, leaving C untouched rather than partial. Both the host rejection in IsSupportedArgument
     * and the device-side epilogue dispatch read this constant, so the two cannot drift apart.
     *
     * CK_TILE_FORCE_SINGLE_TAIL_HANDLER elides the atomic_add arm of that dispatch entirely, so in
     * that build no epilogue has a split-K store path. It belongs in this constant rather than in a
     * second #if at the use site, or the host answers "supported" for a device that cannot store.
     */
    static constexpr bool EpilogueSupportsSplitK = []() {
#if defined(CK_TILE_FORCE_SINGLE_TAIL_HANDLER)
        return false;
#else
        return epilogue_can_accumulate_v<EpiloguePipeline> &&
               (EpiloguePipeline::GetVectorSizeC() % 2 == 0 ||
                !is_any_of<EDataType, fp16_t, bf16_t>::value);
#endif
    }();

    // Wavelet pipelines launch load waves beyond the math waves BlockGemm maps onto the C tile.
    static constexpr index_t kBlockSize = GemmPipelineLaunchBlockSize<GemmPipeline>;

    /// Named barriers this kernel arms for GemmPipeline; void when it synchronises without them.
    using barrier_pipeline = barrier_pipeline_of_t<GemmPipeline>;

    // Detect persistent kernel support to select appropriate entry point
    struct has_persistent_kernel
    {
        template <typename T>
        using has_persistent_type = decltype(T::UsePersistentKernel);

        static constexpr bool value = []() {
            if constexpr(is_detected<has_persistent_type, GemmPipeline>{})
                return GemmPipeline::UsePersistentKernel;
            else
                return false;
        }();
    };
    static constexpr bool PersistentKernel = has_persistent_kernel::value;

    // Not every pipeline exposes LargeTensors; when absent the default 32-bit path is used.
    struct has_large_tensors
    {
        template <typename T>
        using has_large_tensors_type = decltype(T::LargeTensors);

        static constexpr bool value = []() {
            if constexpr(is_detected<has_large_tensors_type, GemmPipeline>{})
                return GemmPipeline::LargeTensors;
            else
                return false;
        }();
    };
    static constexpr bool LargeTensors = has_large_tensors::value;

    static constexpr bool ClusterLaunch =
        (TilePartitioner::BlockGemmShape::kclusterM * TilePartitioner::BlockGemmShape::kclusterN *
             TilePartitioner::BlockGemmShape::kclusterK >
         1);

    template <typename T>
    using has_grid_2d = decltype(T::kGrid2D);
    /// The partitioner's GridSize is 2D without a cluster (GemmTile2DNMajorPartitioner).
    static constexpr bool kPartitionerGrid2D = []() {
        if constexpr(is_detected<has_grid_2d, TilePartitioner>{})
            return TilePartitioner::kGrid2D;
        else
            return false;
    }();

    static constexpr auto I0 = number<0>();
    static constexpr auto I1 = number<1>();
    static constexpr auto I2 = number<2>();
    static constexpr auto I3 = number<3>{};

    static constexpr index_t NumATensor = AsDataType::size();
    static constexpr index_t NumBTensor = BsDataType::size();
    static constexpr index_t NumDTensor = DsDataType::size();

    using ADataType = remove_cvref_t<std::tuple_element_t<I0, AsDataType>>;
    using BDataType = remove_cvref_t<std::tuple_element_t<I0, BsDataType>>;

    static constexpr index_t APackedSize = numeric_traits<ADataType>::PackedSize;
    static constexpr index_t BPackedSize = numeric_traits<BDataType>::PackedSize;

    static_assert(AsLayout::size() == AsDataType::size(),
                  "The size of AsLayout and AsDataType should be the same");

    static_assert(BsLayout::size() == BsDataType::size(),
                  "The size of BsLayout and BsDataType should be the same");

    static_assert(DsLayout::size() == DsDataType::size(),
                  "The size of DsLayout and DsDataType should be the same");

    static_assert(!GemmPipeline::BlockGemmShape::PermuteA, "Not implemented!");

    using KernelArgs =
        UniversalGemmKernelArgs<AsLayout::size(), BsLayout::size(), DsLayout::size()>;

    // Whether TilePartitioner opts into per-k-split output slicing via
    // GetOutputOffset(kargs, k_id), which a two-stage split-K reduction needs so that each split
    // writes its own workspace slice.
    //
    // Must stay below KernelArgs: the probe names that exact type, so it is ill-formed -- and
    // silently false for every partitioner -- if declared before the alias.
    struct has_tile_partitioner_output_offset_impl
    {
        // Lvalue, not rvalue: both call sites pass `kargs`, a by-value parameter, as an lvalue.
        // Probing with an rvalue would miss a `KernelArgs&` overload -- silently re-deadening this
        // path -- and would accept a `KernelArgs&&` one that then fails to compile at the call.
        template <typename T>
        using has_get_output_offset_t =
            decltype(T::GetOutputOffset(std::declval<KernelArgs&>(), std::declval<index_t>()));

        static constexpr bool value = is_detected<has_get_output_offset_t, TilePartitioner>::value;
    };
    static constexpr bool has_tile_partitioner_output_offset =
        has_tile_partitioner_output_offset_impl::value;

    [[nodiscard]] CK_TILE_HOST static const std::string GetName()
    {
        // clang-format off
        return concat('_', "gemm", gemm_prec_str<ADataType, BDataType>(), GemmPipeline::GetName());
        // clang-format on
    }

    CK_TILE_HOST static constexpr auto GridSize(index_t M, index_t N, index_t KBatch)
    {

        auto grid = TilePartitioner::GridSize(M, N);
        if constexpr(std::is_same_v<decltype(grid), dim3>)
        {
            // GridSize returns dim3: preserve x, y dimensions and add z for batch; used in cluster
            // launch
            return dim3(grid.x, grid.y, KBatch);
        }
        else
        {
            // GridSize returns index_t: use as 1D grid
            return dim3(grid, 1, KBatch);
        }
    }

    CK_TILE_HOST static constexpr auto ClusterSize()
    {
        using S = typename TilePartitioner::BlockGemmShape;
        // The 2D partitioner walks N tiles along grid x and M tiles along grid y.
        if constexpr(kPartitionerGrid2D)
            return dim3(S::kclusterN, S::kclusterM, S::kclusterK);
        else
            return dim3(S::kclusterM, S::kclusterN, S::kclusterK);
    }

    /**
     * @brief Calculate grid size that maximizes hardware utilization for persistent kernels.
     * @return Grid size that fills all compute units at maximum occupancy.
     * @note Persistent kernels loop over tiles, so grid size should match hardware capacity
     *       rather than problem size.
     */
    CK_TILE_HOST static auto MaxOccupancyGridSize(const stream_config& s) -> dim3
    {
        const auto kernel = kentry<1, SelfType, typename SelfType::KernelArgs>;
        int occupancy;
        ck_tile::hip_check_error(
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, BlockSize().x, 0));

        const int grid_size = get_available_compute_units(s) * max(occupancy, 1);
        return dim3(grid_size, 1, 1);
    }

    CK_TILE_HOST static auto BlockSize()
    {
        if(ck_tile::is_wave32())
        {
            return dim3(kBlockSize / 2);
        }
        else
        {
            return dim3(kBlockSize);
        }
    }

    CK_TILE_HOST static constexpr KernelArgs
    MakeKernelArgs(const UniversalGemmHostArgs<NumATensor, NumBTensor, NumDTensor>& hostArgs)
    {
        return KernelArgs{hostArgs.as_ptr,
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
                          hostArgs.async_input_scheduler};
    }

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return max(GemmPipeline::GetSmemSize(), EpiloguePipeline::GetSmemSize());
    }

    struct SplitKBatchOffset
    {
        // Balances K-dimension work across batches to maximize parallelism while minimizing
        // load imbalance. Uses ceil division to distribute remainder work evenly.
        __device__ SplitKBatchOffset(const KernelArgs& kargs, const index_t k_id = blockIdx.z)
        {
            if constexpr(!kPipelineSupportsSplitK)
            {
                as_k_split_offset.fill(0);
                bs_k_split_offset.fill(0);
                splitted_k = kargs.K;
                return;
            }
            constexpr auto K1     = TilePartitioner::BlockGemmShape::WarpTile::at(number<2>{});
            const index_t num_all = amd_wave_read_first_lane(
                kargs.K / K1); // num of all loops not including potential tail
            index_t num_full = amd_wave_read_first_lane(num_all % kargs.k_batch);
            num_full         = num_full == 0 ? kargs.k_batch : num_full;

            const index_t num_full_iters =
                amd_wave_read_first_lane(std::max(integer_divide_ceil(num_all, kargs.k_batch), 1));
            const index_t full_k_read    = num_full_iters * K1;
            const index_t partial_k_read = (num_full_iters - 1) * K1;

            static_for<0, NumATensor, 1>{}([&](auto index) {
                using AiLayout = remove_cvref_t<std::tuple_element_t<index.value, AsLayout>>;
                if constexpr(std::is_same_v<tensor_layout::gemm::RowMajor, AiLayout>)
                {
                    as_k_split_offset[index] =
                        amd_wave_read_first_lane(std::min(k_id, num_full) * full_k_read +
                                                 std::max(k_id - num_full, 0) * partial_k_read);
                }
                else if constexpr(std::is_same_v<tensor_layout::gemm::ColumnMajor, AiLayout>)
                {
                    as_k_split_offset[index] =
                        amd_wave_read_first_lane((std::min(k_id, num_full) * full_k_read +
                                                  std::max(k_id - num_full, 0) * partial_k_read) *
                                                 kargs.stride_As[index]);
                }
            });

            static_for<0, NumBTensor, 1>{}([&](auto index) {
                using BiLayout = remove_cvref_t<std::tuple_element_t<index.value, BsLayout>>;
                if constexpr(std::is_same_v<tensor_layout::gemm::RowMajor, BiLayout>)
                {
                    bs_k_split_offset[index] =
                        amd_wave_read_first_lane((std::min(k_id, num_full) * full_k_read +
                                                  std::max(k_id - num_full, 0) * partial_k_read) *
                                                 kargs.stride_Bs[index]);
                }
                else if constexpr(std::is_same_v<tensor_layout::gemm::ColumnMajor, BiLayout>)
                {
                    bs_k_split_offset[index] =
                        amd_wave_read_first_lane(std::min(k_id, num_full) * full_k_read +
                                                 std::max(k_id - num_full, 0) * partial_k_read);
                }
            });

            if(k_id == kargs.k_batch - 1)
            {
                splitted_k = kargs.K - std::min(k_id, num_full) * full_k_read -
                             std::max(k_id - num_full, 0) * partial_k_read;
            }
            else if(k_id < num_full)
            {
                splitted_k = full_k_read;
            }
            else
            {
                splitted_k = partial_k_read;
            }
        }

        std::array<index_t, NumATensor> as_k_split_offset;
        std::array<index_t, NumBTensor> bs_k_split_offset;
        index_t splitted_k;
    };

    template <typename T>
    using has_ksplit_check_type = decltype(&T::IsSupportedKSplit);

    template <typename T>
    using has_rebases_e_type = decltype(T::kRebasesE);
    /// True for an epilogue that rebases E's view per tile with a 64-bit pointer
    /// (TdmEpilogueRebaseE), so E may exceed 2^31 elements.
    static constexpr bool EpilogueRebasesE = []() {
        if constexpr(is_detected<has_rebases_e_type, EpiloguePipeline>{})
            return static_cast<bool>(EpiloguePipeline::kRebasesE);
        else
            return false;
    }();

    // for skipping validation of launch parameters especially for TDM where padding is unused
    struct has_skip_check_valid_launch_params
    {
        static constexpr bool value = pipeline_is_tdm_v<GemmPipeline>;
    };

    /// True for the gfx125 TDM pipelines (CompTDM V1, V2 and V3 through inheritance, the
    /// producer/consumer pipeline and the run-ahead pipeline): they expose
    /// skipCheckValidLaunchParams and consume tuples of A/B windows. UniversalGemmKernel also pairs
    /// them with a non-TDM epilogue (e.g. CShuffleEpilogue for split-K), subject to the whole-tile
    /// checks in IsSupportedArgument unless the pipeline declares kSupportsTdmSplitK (comp_tdm_v3).
    /// Kernels that host them take a dedicated TDM path.
    static constexpr bool kIsTdmPipeline = has_skip_check_valid_launch_params::value;

    // Only pipelines that rebase their input windows may use tile-local size checks.
    static constexpr bool kTdmWideA = kIsTdmPipeline && detail::gemm_wide_a_v<GemmPipeline>;
    static constexpr bool kTdmWideB = kIsTdmPipeline && detail::gemm_wide_b_v<GemmPipeline>;
    static constexpr bool kTdmWide  = kTdmWideA || kTdmWideB;

    /// True for the TDM and named-barrier pipelines, which only run on gfx125
    /// (pipeline_requires_gfx125_v, shared with the dispatcher's kernel selection).
    /// IsSupportedArgument rejects them on any other device.
    static constexpr bool kRequiresGfx125 = pipeline_requires_gfx125_v<GemmPipeline>;

    template <typename T>
    using has_gemm_kernel_only = decltype(T::kGemmKernelOnly);
    /// True for a pipeline validated only in this kernel itself, persistent or not (comp_tdm_ra).
    /// Every kernel that derives from or wraps UniversalGemmKernel static_asserts against it:
    /// through kIsPlainGemmOnlyPipeline, which it implies, and directly in the batched, Stream-K
    /// and MX kernels, which accept plain-GEMM-only pipelines.
    static constexpr bool kIsGemmKernelOnlyPipeline = []() {
        // Wide covers plain GEMM only, not e.g. the batched kernel's i32 batch offsets.
        if constexpr(kTdmWide)
            return true;
        else if constexpr(is_detected<has_gemm_kernel_only, GemmPipeline>{})
            return static_cast<bool>(GemmPipeline::kGemmKernelOnly);
        else
            return false;
    }();

    template <typename T>
    using has_plain_gemm_only = decltype(T::kPlainGemmOnly);
    /// True for a pipeline tested only in the plain, batched, Stream-K and MX GEMM kernels
    /// (comp_tdm_v3), and for every kIsGemmKernelOnlyPipeline. The multi-D, grouped, multi-ABD
    /// and batched-contraction kernels static_assert against it.
    static constexpr bool kIsPlainGemmOnlyPipeline = []() {
        if constexpr(is_detected<has_plain_gemm_only, GemmPipeline>{})
            return static_cast<bool>(GemmPipeline::kPlainGemmOnly) || kIsGemmKernelOnlyPipeline;
        else
            return kIsGemmKernelOnlyPipeline;
    }();

    template <typename T>
    using has_supports_multi_d = decltype(T::kSupportsMultiD);
    /// True for a kIsPlainGemmOnlyPipeline that is also validated in the multi-D kernel
    /// (comp_tdm_ra with TdmMultiDEpilogue). GemmMultiDKernel accepts it; every other kernel that
    /// rejects kIsPlainGemmOnlyPipeline still does.
    static constexpr bool kPipelineSupportsMultiD = []() {
        if constexpr(!kTdmWide && is_detected<has_supports_multi_d, GemmPipeline>{})
            return static_cast<bool>(GemmPipeline::kSupportsMultiD);
        else
            return false;
    }();

    template <typename T>
    using has_supports_stream_k = decltype(T::kSupportsStreamK);
    /// True for a kIsGemmKernelOnlyPipeline that is also validated in the Stream-K kernel
    /// (comp_tdm_ra). StreamKKernel accepts it; the batched and MX kernels still reject it.
    static constexpr bool kPipelineSupportsStreamK = []() {
        if constexpr(!kTdmWide && is_detected<has_supports_stream_k, GemmPipeline>{})
            return static_cast<bool>(GemmPipeline::kSupportsStreamK);
        else
            return false;
    }();

    template <typename T>
    using has_split_k = decltype(T::kSupportsSplitK);
    /// False for a pipeline that only runs k_batch == 1 (its kernel rejects k_batch != 1):
    /// SplitKBatchOffset is then the whole K with no offset.
    static constexpr bool kPipelineSupportsSplitK = []() {
        if constexpr(is_detected<has_split_k, GemmPipeline>{})
            return static_cast<bool>(GemmPipeline::kSupportsSplitK);
        else
            return true;
    }();

    template <typename T>
    using has_exact_pad_mn = decltype(T::kExactPadMN);
    /// True for a pipeline whose kPadM is false only when its tiles divide M: the E view then pads
    /// M only as kPadM says.
    static constexpr bool kPipelineExactPadMN = []() {
        if constexpr(is_detected<has_exact_pad_mn, GemmPipeline>{})
            return static_cast<bool>(GemmPipeline::kExactPadMN);
        else
            return false;
    }();

    template <typename T>
    using has_tdm_split_k = decltype(T::kSupportsTdmSplitK);
    /// True for a TDM pipeline tested with split-K, including splits that end inside a K tile
    /// (comp_tdm_v3). With a split-K-capable epilogue (CShuffle) such a pipeline may run
    /// k_batch > 1 and is exempt from IsSupportedArgument's whole-tile checks. The
    /// producer/consumer pipeline may also run k_batch > 1 with that epilogue, but only with
    /// whole-K-tile splits. The other TDM pipelines reject it whatever the epilogue, as does any
    /// TDM pipeline with a TDM epilogue.
    static constexpr bool kPipelineSupportsTdmSplitK = []() {
        if constexpr(is_detected<has_tdm_split_k, GemmPipeline>{})
            return static_cast<bool>(GemmPipeline::kSupportsTdmSplitK);
        else
            return false;
    }();

    /// @brief Host checks of the C tensor against the epilogue's vector stores: if the contiguous
    ///        dimension of C is not a multiple of the tile, it needs padding, and it must be a
    ///        multiple of the C vector size.
    CK_TILE_HOST static bool IsCTensorSupported(const KernelArgs& kargs)
    {
        if constexpr(std::is_same_v<CLayout, tensor_layout::gemm::RowMajor>)
        {
            if(kargs.N % TilePartitioner::NPerBlock != 0 && GemmPipeline::kPadN == false)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR(
                        "Can't support N that is not a multiple of NPerBlock without padding!");
                }
                return false;
            }
            if(kargs.N % EpiloguePipeline::GetVectorSizeC() != 0)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("N is not a multiple of vector load size for C tensor!");
                }
                return false;
            }
        }
        else
        {
            if(kargs.M % TilePartitioner::MPerBlock != 0 && GemmPipeline::kPadM == false)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR(
                        "Can't support M that is not a multiple of MPerBlock without padding!");
                }
                return false;
            }
            if(kargs.M % EpiloguePipeline::GetVectorSizeC() != 0)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("M is not a multiple of vector load size for C tensor!");
                }
                return false;
            }
        }
        return true;
    }

    /// @brief The A, B, D and E sizes for a TDM pipeline: the 32-bit view the kernel builds of
    ///        each must stay under 2^31 elements and 2^31 bytes.
    /// @details TDM pipelines take no LargeTensors. A view spans one tile instead of the whole
    ///          tensor where the tensor is rebased per tile at a 64-bit offset: A by WideA, B by
    ///          WideB (the pipeline's TdmGemmTraits), E by an epilogue that rebases E
    ///          (EpilogueRebasesE: any E size), and A and E by a derived kernel's M offsetting
    ///          (ClampMToOffsettedTile). WideA leaves E whole. D is never rebased.
    CK_TILE_HOST static bool IsTdmTensorSizeSupported(const KernelArgs& kargs)
    {
        const index_t m_extent = SelfType::ClampMToOffsettedTile(kargs.M, 0);
        const index_t a_rows = kTdmWideA ? std::min(kargs.M, TilePartitioner::MPerBlock) : m_extent;
        const index_t b_cols = kTdmWideB ? std::min(kargs.N, TilePartitioner::NPerBlock)
                                         : SelfType::ClampNToOffsettedTile(kargs.N, 0);

        bool large_a = false, large_b = false, large_d = false;
        static_for<0, NumATensor, 1>{}([&](auto i) {
            using AiLayout   = remove_cvref_t<std::tuple_element_t<i.value, AsLayout>>;
            using AiDataType = remove_cvref_t<std::tuple_element_t<i.value, AsDataType>>;
            large_a =
                large_a || IsLargeTensor<AiLayout, AiDataType>(a_rows, kargs.K, kargs.stride_As[i]);
        });
        static_for<0, NumBTensor, 1>{}([&](auto i) {
            using BiLayout   = remove_cvref_t<std::tuple_element_t<i.value, BsLayout>>;
            using BiDataType = remove_cvref_t<std::tuple_element_t<i.value, BsDataType>>;
            large_b =
                large_b || IsLargeTensor<BiLayout, BiDataType>(kargs.K, b_cols, kargs.stride_Bs[i]);
        });
        static_for<0, NumDTensor, 1>{}([&](auto i) {
            using DiLayout   = remove_cvref_t<std::tuple_element_t<i.value, DsLayout>>;
            using DiDataType = remove_cvref_t<std::tuple_element_t<i.value, DsDataType>>;
            large_d          = large_d ||
                      IsLargeTensor<DiLayout, DiDataType>(kargs.M, kargs.N, kargs.stride_Ds[i]);
        });
        bool large_e = false;
        if constexpr(!EpilogueRebasesE)
            large_e = IsLargeTensor<CLayout, EDataType>(m_extent, kargs.N, kargs.stride_E);

        if(large_a)
            return RejectTdm("GEMM", "needs WideA (TdmGemmTraits) for A past 2^31");
        if(large_b)
            return RejectTdm("GEMM", "needs WideB (TdmGemmTraits) for B past 2^31");
        if(large_d)
            return RejectTdm("GEMM", "does not support a D tensor past 2^31");
        if(large_e)
            return RejectTdm("GEMM",
                             "needs an epilogue that rebases E (kRebasesE) for E past 2^31");
        return true;
    }

    /// @brief Host checks shared by the kernels that host a TDM pipeline.
    /// @details The TDM epilogues overwrite E, so split-K is not possible, and the pipelines
    ///          need at least one K tile. A, B and E must be aligned to
    ///          TDMElementTraits<T>::alignment: the TDM unit, so that every address the TDM
    ///          generates (a byte base address plus whole units) is unit-aligned, and at least
    ///          alignof(T), because buffer_view holds the pointer as a T* and offsets it in
    ///          elements of T. That is the element size for 1-, 2-, 4- and 8-byte scalars; a
    ///          12-byte 6-bit pack has a 1-byte unit, so its 4 comes from alignof(T) alone.
    ///          IsSupportedArgument ends with this check for TDM pipelines, after its k_batch
    ///          guards and, for a non-TDM epilogue and a pipeline without kSupportsTdmSplitK, its
    ///          tile-multiple checks, and it rejects every TDM pipeline on a non-gfx125 device
    ///          first. The MultiD GEMM, grouped GEMM, batched contraction, MX GEMM and Stream-K
    ///          kernels also call this and IsTdmDeviceSupported themselves, with their own
    ///          k_batch and operation name.
    CK_TILE_HOST static bool IsTdmArgumentSupported(const char* op_name,
                                                    index_t k_batch,
                                                    index_t K,
                                                    const void* a_ptr,
                                                    const void* b_ptr,
                                                    const void* e_ptr)
    {
        const auto aligned = [](const void* p, std::size_t alignment) {
            return reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
        };
        if(k_batch != 1)
        {
            return RejectTdm(op_name, "does not support split-K (k_batch != 1)");
        }
        if(K <= 0)
        {
            return RejectTdm(op_name, "requires K > 0");
        }
        if(!aligned(a_ptr, TDMElementTraits<ADataType>::alignment) ||
           !aligned(b_ptr, TDMElementTraits<BDataType>::alignment) ||
           !aligned(e_ptr, TDMElementTraits<EDataType>::alignment))
        {
            return RejectTdm(op_name,
                             "requires A/B/E pointers aligned to TDMElementTraits<T>::alignment "
                             "(the element size, or 4 bytes for the 12-byte 6-bit packs)");
        }
        return true;
    }

    /// @brief The TDM pipelines only exist on gfx125.
    CK_TILE_HOST static bool IsTdmDeviceSupported(const char* op_name)
    {
        return is_gfx125_supported() || RejectTdm(op_name, "requires a gfx125 device");
    }

    private:
    // Check the view after any rebasing. Tensor offsets count logical elements before
    // packing, while buffer offsets count bytes. Both must fit in signed 32 bits.
    template <typename Layout, typename DataType>
    CK_TILE_HOST static bool IsLargeTensor(index_t rows, index_t cols, index_t stride)
    {
        constexpr size_t SizeLimit  = size_t{1} << 31;
        constexpr size_t PackedSize = numeric_traits<remove_cvref_t<DataType>>::PackedSize;
        constexpr bool RowMajor =
            std::is_same_v<tensor_layout::gemm::RowMajor, remove_cvref_t<Layout>>;
        const size_t n     = static_cast<size_t>(RowMajor ? rows : cols);
        const size_t elems = n * static_cast<size_t>(stride);
        const size_t bytes = elems * sizeof(DataType) / PackedSize;
        return std::max(elems, bytes) >= SizeLimit;
    }

    CK_TILE_HOST static bool RejectTdm(const char* op_name, const char* reason)
    {
        if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
        {
            CK_TILE_ERROR(op_name, " with a TDM pipeline ", reason, "!");
        }
        return false;
    }

    public:
    // Large single-dimension support (a byte extent exceeding the 2GB buffer-addressing limit)
    // is routed through 64-bit global load/store instead of buffer addressing. Two B layouts are
    // excluded: PermuteB addresses B through a merged K0/K1 transform chain, and Preshuffle uses
    // a flat (kFlatN, kFlatK) descriptor whose tile extents do not match the NPerBlock/KPerBlock
    // pad guards below, so neither can be masked correctly on the unmasked global path.
    CK_TILE_HOST_DEVICE static constexpr bool IsLargeTensorGlobalLoadSupported()
    {
        return !GemmPipeline::BlockGemmShape::PermuteB && !GemmPipeline::Preshuffle;
    }

    // Whether the compile-time LargeTensors opt-in is active and the configuration is one the
    // global load/store path supports.
    CK_TILE_HOST_DEVICE static constexpr bool UseLargeTensorGlobalLoad()
    {
        return LargeTensors && IsLargeTensorGlobalLoadSupported();
    }

    // True when the kernel shifts the A and E base pointers by the M tile before building their
    // descriptors, so those descriptors span at most one M tile however large M is. Not virtual:
    // a derived kernel opts in by declaring its own version, which hides this one and is found
    // through SelfType. Declaring it without performing the shift corrupts memory; performing the
    // shift without declaring it only loses large-M support.
    CK_TILE_HOST_DEVICE static constexpr bool IsLargeTensorMOffsettingSupported() { return false; }

    // Single definition of the offsetted M extent, shared by the host-side large-tensor guard
    // (i_m = 0) and the derived kernel's device-side clamp so the two cannot drift apart.
    CK_TILE_HOST_DEVICE static index_t ClampMToOffsettedTile(index_t M, index_t i_m)
    {
        if constexpr(SelfType::IsLargeTensorMOffsettingSupported())
        {
            return std::min(M - i_m, TilePartitioner::MPerBlock);
        }
        else
        {
            return M;
        }
    }

    // The same opt-in for the B base pointers along N: the B descriptors then span at most one N
    // tile. E keeps all of N, so only B is checked against the offsetted extent.
    CK_TILE_HOST_DEVICE static constexpr bool IsLargeTensorNOffsettingSupported() { return false; }

    CK_TILE_HOST_DEVICE static index_t ClampNToOffsettedTile(index_t N, index_t i_n)
    {
        if constexpr(SelfType::IsLargeTensorNOffsettingSupported())
        {
            return std::min(N - i_n, TilePartitioner::NPerBlock);
        }
        else
        {
            return N;
        }
    }

    // Pad/guard sequence for a 2D block tile. The leading (strided) dimension carries the
    // 64-bit global-path OOB guard (that path has no hardware bounds check); the contiguous
    // dimension carries its tile pad, plus the guard when it is the contraction (K) dimension
    // on the global path -- the prefetch-past-end case.
    template <bool GlobalLoad,
              bool LeadingIsDim0,
              bool PadContiguous,
              bool ContiguousIsContractionK>
    CK_TILE_DEVICE static constexpr auto MakeBlockPadSequence()
    {
        constexpr bool leading_pad    = GlobalLoad;
        constexpr bool contiguous_pad = (ContiguousIsContractionK && GlobalLoad) || PadContiguous;
        if constexpr(LeadingIsDim0)
        {
            return sequence<leading_pad, contiguous_pad>{};
        }
        else
        {
            return sequence<contiguous_pad, leading_pad>{};
        }
    }

    CK_TILE_HOST static bool IsSupportedArgument(const KernelArgs& kargs)
    {
        // Named-barrier pipelines and TDM pipelines alike compile only an inert fallback on
        // other targets, so a non-gfx125 device must be rejected here, not left to return zeros.
        if constexpr(kRequiresGfx125)
        {
            if(!is_gfx125_supported())
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("TDM / named-barrier pipelines require gfx1250!");
                }
                return false;
            }
        }
        // Check the extent of each 32-bit view after any per-tile rebasing.
        // This precedes the skipCheckValidLaunchParams short-circuit below. That opt-out exists
        // for pipelines that bound-clip on real descriptor extents (TDM), so the divisibility
        // and vector-alignment checks do not apply to them; it is not an opt-out from memory
        // safety. Skipping this one lets a TDM pipeline form a wrapped global address and fault.
        if constexpr(kIsTdmPipeline)
        {
            if(!IsTdmTensorSizeSupported(kargs))
                return false;
        }
        else if constexpr(!UseLargeTensorGlobalLoad())
        {
            // A and E are addressed through descriptors a derived kernel may restrict to a
            // single M tile, and B through ones it may restrict to a single N tile; D is not, so
            // it is checked against the full kargs.M and kargs.N below.
            const index_t m_extent = SelfType::ClampMToOffsettedTile(kargs.M, 0);
            const index_t n_extent = SelfType::ClampNToOffsettedTile(kargs.N, 0);

            const bool any_large_tensor = [&]() {
                bool r = false;

                static_for<0, NumATensor, 1>{}([&](auto i) {
                    using AiLayout   = remove_cvref_t<std::tuple_element_t<i.value, AsLayout>>;
                    using AiDataType = remove_cvref_t<std::tuple_element_t<i.value, AsDataType>>;
                    r                = r ||
                        IsLargeTensor<AiLayout, AiDataType>(m_extent, kargs.K, kargs.stride_As[i]);
                });
                static_for<0, NumBTensor, 1>{}([&](auto i) {
                    using BiLayout   = remove_cvref_t<std::tuple_element_t<i.value, BsLayout>>;
                    using BiDataType = remove_cvref_t<std::tuple_element_t<i.value, BsDataType>>;
                    r                = r ||
                        IsLargeTensor<BiLayout, BiDataType>(kargs.K, n_extent, kargs.stride_Bs[i]);
                });
                static_for<0, NumDTensor, 1>{}([&](auto i) {
                    using DiLayout   = remove_cvref_t<std::tuple_element_t<i.value, DsLayout>>;
                    using DiDataType = remove_cvref_t<std::tuple_element_t<i.value, DsDataType>>;
                    r                = r ||
                        IsLargeTensor<DiLayout, DiDataType>(kargs.M, kargs.N, kargs.stride_Ds[i]);
                });
                // An epilogue that rebases E per tile (TdmEpilogue with kRebasesE) stores any E
                // size; the A, B and D checks still apply.
                if constexpr(!EpilogueRebasesE)
                {
                    r = r || IsLargeTensor<CLayout, EDataType>(m_extent, kargs.N, kargs.stride_E);
                }

                return r;
            }();

            if(any_large_tensor)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("Can't support large tensors without the LargeTensors trait!");
                }
                return false;
            }
        }

        // These k_batch guards precede the skipCheckValidLaunchParams short-circuit below, for the
        // same reason the large-tensor check above does. Behind it they would report "supported"
        // for a k_batch beyond the K-step count, where SplitKBatchOffset yields a negative
        // splitted_k and the A/B descriptor extents underflow, and for an epilogue with no split-K
        // store path at all, where RunGemm can only trap.
        if constexpr(!EpilogueSupportsSplitK)
        {
            if(kargs.k_batch != 1)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("Conditions not met for Kbatch >1 !");
                }
                return false;
            }
        }

        if(integer_divide_ceil(kargs.K, GemmPipeline::BlockGemmShape::WarpTile::at(number<2>{})) <
           kargs.k_batch)
        {
            if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
            {
                CK_TILE_ERROR("KBatch exceeds the number of K steps: the split offsets would be "
                              "degenerate!");
            }
            return false;
        }

        // A TDM pipeline clips its A/B loads to the real extents, which is why the
        // skipCheckValidLaunchParams short-circuit below drops the divisibility checks. Paired
        // with a non-TDM epilogue, C is stored through MakeCBlockWindows instead, and the TDM
        // pipelines run with kPadM = kPadN = false. That view masks the non-contiguous dimension
        // itself (it pads it for bf16 atomic_add and the 64-bit global path); otherwise a tile
        // past the last row (row-major) or column (column-major) lies beyond the buffer range and
        // the hardware drops it. A ragged tile along the contiguous dimension is covered by
        // neither: its excess lanes address the start of the next row of C, inside the buffer, so
        // a buffer store or atomic writes them, and a bf16 global atomic is not masked at all.
        //
        // Split-K is also held to whole K tiles per split. SplitKBatchOffset cuts K at WarpTile K
        // granularity. The TDM loads clip each split to its own splitted_k, so a ragged split
        // would be zero-filled rather than read the next split's data, but only whole-tile splits
        // have been validated on hardware.
        //
        // A pipeline that declares kSupportsTdmSplitK (comp_tdm_v3) is exempt: unlike the other TDM
        // pipelines, it is validated with a padded C and with splits that end inside a K tile, and
        // IsCTensorSupported below still checks its C store.
        if constexpr(kIsTdmPipeline && !is_tdm_epilogue_v<EpiloguePipeline> &&
                     !kPipelineSupportsTdmSplitK)
        {
            constexpr bool kCRowMajor = std::is_same_v<CLayout, tensor_layout::gemm::RowMajor>;
            if(kCRowMajor ? kargs.N % TilePartitioner::NPerBlock != 0
                          : kargs.M % TilePartitioner::MPerBlock != 0)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("A TDM pipeline with a non-TDM epilogue needs the contiguous "
                                  "dimension of C (N if row-major, M if column-major) to be a "
                                  "multiple of its block tile!");
                }
                return false;
            }
            // K % (KPerBlock * k_batch) == 0, written without the int32 product, which can
            // overflow for a large K and k_batch.
            if(kargs.k_batch > 1 && (kargs.K % kargs.k_batch != 0 ||
                                     (kargs.K / kargs.k_batch) % TilePartitioner::KPerBlock != 0))
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("A TDM pipeline needs K to be a multiple of k_batch * KPerBlock "
                                  "for split-K!");
                }
                return false;
            }
        }

        // A pipeline may restrict the K range each workgroup runs (e.g. comp_tdm_v3's read-ahead
        // loop needs an even K-tile count per split).
        if constexpr(is_detected<has_ksplit_check_type, GemmPipeline>{})
        {
            constexpr index_t kKStep = GemmPipeline::BlockGemmShape::WarpTile::at(number<2>{});
            if(!GemmPipeline::IsSupportedKSplit(kargs.K, kargs.k_batch, kKStep))
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("The pipeline does not support this K / k_batch (read-ahead K "
                                  "loop: an even K-tile count per split)");
                }
                return false;
            }
        }

        if constexpr(has_skip_check_valid_launch_params::value)
        {
            // Apply the same TDM checks as the kernels that host a TDM pipeline, including their
            // split-K rejection: the TDM epilogue overwrites C, and only comp_tdm_v3 and the
            // producer/consumer pipeline are tested with split-K. A pipeline that declares
            // kSupportsTdmSplitK (comp_tdm_v3), or the producer/consumer pipeline, with a
            // split-K-capable epilogue (CShuffle) adds each split into C atomically, its TDM loads
            // clipped to the split's K range, so k_batch > 1 is not rejected here for it. The
            // producer/consumer pipeline's whole-tile split checks above already ran.
            constexpr bool kSplitKValidated =
                kPipelineSupportsTdmSplitK || is_wavelet_pipeline<GemmPipeline>;
            const index_t tdm_k_batch =
                (is_tdm_epilogue_v<EpiloguePipeline> || !kSplitKValidated) ? kargs.k_batch : 1;
            if(!IsTdmArgumentSupported(
                   "GEMM", tdm_k_batch, kargs.K, kargs.as_ptr[0], kargs.bs_ptr[0], kargs.e_ptr))
            {
                return false;
            }
            // A TDM epilogue clips C in hardware. Any other epilogue (CShuffle, with comp_tdm_v3)
            // writes C with vector stores, which need the usual C checks: an N (M) that is not a
            // multiple of the tile needs kPadN (kPadM), and N (M) must be a multiple of the C
            // vector size. Without them a partial vector writes past the row end into the next
            // row.
            if constexpr(!is_tdm_epilogue_v<EpiloguePipeline>)
            {
                return IsCTensorSupported(kargs);
            }
            return true;
        }

        const auto vectorSizeA = is_wave32() ? GemmPipeline::template GetVectorSizeA<true>()
                                             : GemmPipeline::template GetVectorSizeA<false>();
        bool AsTensorIsValid   = {true};
        static_for<0, NumATensor, 1>{}([&](auto index) {
            using AiLayout = remove_cvref_t<std::tuple_element_t<index.value, AsLayout>>;
            if constexpr(std::is_same_v<AiLayout, tensor_layout::gemm::RowMajor>)
            {
                if(kargs.K % (TilePartitioner::KPerBlock * kargs.k_batch) != 0 &&
                   GemmPipeline::kPadK == false)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR(
                            "Can't support K that is not a multiple of k_batch * KPerBlock "
                            "without padding!");
                    }
                    AsTensorIsValid = false;
                }
                if(kargs.K % vectorSizeA != 0)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("K is not a multiple of vector load size for A tensor!");
                    }
                    AsTensorIsValid = false;
                }
            }
            else
            {
                if(kargs.M % TilePartitioner::MPerBlock != 0 && GemmPipeline::kPadM == false)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR(
                            "Can't support M that is not a multiple of MPerBlock without padding!");
                    }
                    AsTensorIsValid = false;
                }
                if(kargs.M % vectorSizeA != 0)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("M is not a multiple of vector load size for A tensor!");
                    }
                    AsTensorIsValid = false;
                }
            }
        });

        bool BsTensorIsValid   = {true};
        const auto vectorSizeB = is_wave32() ? GemmPipeline::template GetVectorSizeB<true>()
                                             : GemmPipeline::template GetVectorSizeB<false>();
        static_for<0, NumBTensor, 1>{}([&](auto index) {
            using BiLayout = remove_cvref_t<std::tuple_element_t<index.value, BsLayout>>;
            if constexpr(std::is_same_v<BiLayout, tensor_layout::gemm::RowMajor>)
            {
                if(kargs.N % TilePartitioner::NPerBlock != 0 && GemmPipeline::kPadN == false)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR(
                            "Can't support N that is not a multiple of NPerBlock without padding!");
                    }
                    BsTensorIsValid = false;
                }
                if(kargs.N % vectorSizeB != 0)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("N is not a multiple of vector load size for B tensor!");
                    }
                    BsTensorIsValid = false;
                }
            }
            else
            {
                if(kargs.K % (TilePartitioner::KPerBlock * kargs.k_batch) != 0 &&
                   GemmPipeline::kPadK == false)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR(
                            "Can't support K that is not a multiple of k_batch * KPerBlock "
                            "without padding!");
                    }
                    BsTensorIsValid = false;
                }
                if(kargs.K % vectorSizeB != 0)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("K is not a multiple of vector load size for B tensor!");
                    }
                    BsTensorIsValid = false;
                }
            }
        });

        bool DTensorIsValid = {true};
        static_for<0, NumDTensor, 1>{}([&](auto index) {
            using DiLayout = remove_cvref_t<std::tuple_element_t<index.value, DsLayout>>;
            if(std::is_same_v<DiLayout, CLayout> == false)
            {
                // Every other rejection in this function reports itself under
                // CK_TILE_LOGGING; this one used to fail silently, so a kernel
                // simply never ran and the reason had to be found by reading
                // the source. A broadcast scale D (an M-vector with a column
                // layout, paired with a row-major C) hits exactly this path.
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("D tensor layout must match the C layout: D",
                                  index.value,
                                  " is ",
                                  DiLayout::name,
                                  ", but C is ",
                                  CLayout::name,
                                  ". Give D the C layout, or use a kernel/epilogue that "
                                  "supports a transposed D.");
                }
                DTensorIsValid = false;
            }
            if constexpr(std::is_same_v<DiLayout, tensor_layout::gemm::RowMajor>)
            {
                if(kargs.N % TilePartitioner::NPerBlock != 0 && GemmPipeline::kPadN == false)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("Can't support N for tensor D that is not a multiple of "
                                      "NPerBlock without padding!");
                    }
                    DTensorIsValid = false;
                }
                if(kargs.N % EpiloguePipeline::GetVectorSizeD(index) != 0)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("N is not a multiple of vector load size for D tensor!");
                    }
                    DTensorIsValid = false;
                }
            }
            else
            {
                if(kargs.M % TilePartitioner::MPerBlock != 0 && GemmPipeline::kPadM == false)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("Can't support M for tensor D that is not a multiple of "
                                      "MPerBlock without padding!");
                    }
                    DTensorIsValid = false;
                }
                if(kargs.M % EpiloguePipeline::GetVectorSizeD(index) != 0)
                {
                    if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                    {
                        CK_TILE_ERROR("M is not a multiple of vector load size for D tensor!");
                    }
                    DTensorIsValid = false;
                }
            }
        });

        if(!IsCTensorSupported(kargs))
        {
            return false;
        }

        // Verify async scheduler parameters to prevent division-by-zero and invalid memory access
        if(kargs.async_input_scheduler.chunk_signals != nullptr)
        {
            if(kargs.async_input_scheduler.tiles_per_chunk_m == 0)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("tiles_per_chunk_m must be positive when chunk_signals is set!");
                }
                return false;
            }
            if(kargs.async_input_scheduler.num_chunks == 0)
            {
                if(ck_tile::EnvIsEnabled(CK_TILE_ENV(CK_TILE_LOGGING)))
                {
                    CK_TILE_ERROR("num_chunks must be positive when chunk_signals is set!");
                }
                return false;
            }
        }

        return AsTensorIsValid && BsTensorIsValid && DTensorIsValid;
    }

    template <typename ALayout>
    CK_TILE_DEVICE static auto
    MakeDefaultATensorDescriptor(const index_t M, const index_t stride, const index_t k_size)
    {
        if constexpr(std::is_same_v<ALayout, tensor_layout::gemm::RowMajor>)
        {
            return make_naive_tensor_descriptor(make_tuple(M, k_size),
                                                make_tuple(stride, 1),
                                                number<GemmPipeline::GetVectorSizeA()>{},
                                                number<1>{});
        }
        else
        {
            return make_naive_tensor_descriptor(make_tuple(k_size, M),
                                                make_tuple(stride, 1),
                                                number<GemmPipeline::GetVectorSizeA()>{},
                                                number<1>{});
        }
    }

    template <typename BLayout>
    CK_TILE_DEVICE static auto MakeDefaultBTensorDescriptor(const index_t N,
                                                            const index_t K,
                                                            const index_t stride,
                                                            const index_t k_size)
    {
        if constexpr(std::is_same_v<BLayout, tensor_layout::gemm::RowMajor>)
        {
            if constexpr(GemmPipeline::BlockGemmShape::PermuteB)
            {
                constexpr index_t K1          = GemmPipeline::GetSmemPackB();
                const index_t K0              = k_size / K1;
                constexpr index_t VectorSizeB = std::min(K1, GemmPipeline::GetVectorSizeB());
                const auto b_k0_n_k1_desc     = make_naive_tensor_descriptor(make_tuple(K0, N, K1),
                                                                         make_tuple(N * K1, K1, I1),
                                                                         number<VectorSizeB>{},
                                                                         number<1>{});
                return transform_tensor_descriptor(
                    b_k0_n_k1_desc,
                    make_tuple(make_merge_transform(make_tuple(K0, K1)),
                               make_pass_through_transform(N)),
                    make_tuple(sequence<0, 2>{}, sequence<1>{}),
                    make_tuple(sequence<0>{}, sequence<1>{}));
            }
            else
            {
                return make_naive_tensor_descriptor(make_tuple(k_size, N),
                                                    make_tuple(stride, 1),
                                                    number<GemmPipeline::GetVectorSizeB()>{},
                                                    number<1>{});
            }
        }
        else
        {
            if constexpr(GemmPipeline::BlockGemmShape::PermuteB)
            {
                constexpr index_t K1          = GemmPipeline::GetSmemPackB();
                const index_t K0              = k_size / K1;
                constexpr index_t VectorSizeB = std::min(K1, GemmPipeline::GetVectorSizeB());
                const auto b_k0_n_k1_desc     = make_naive_tensor_descriptor(make_tuple(K0, N, K1),
                                                                         make_tuple(N * K1, K1, I1),
                                                                         number<VectorSizeB>{},
                                                                         number<1>{});
                return transform_tensor_descriptor(
                    b_k0_n_k1_desc,
                    make_tuple(make_merge_transform(make_tuple(K0, K1)),
                               make_pass_through_transform(N)),
                    make_tuple(sequence<0, 2>{}, sequence<1>{}),
                    make_tuple(sequence<1>{}, sequence<0>{}));
            }
            else
            {
                if constexpr(GemmPipeline::Preshuffle)
                {
                    index_t kFlatK =
                        GemmPipeline::BlockGemmShape::flatKPerWarp *
                        (k_size / GemmPipeline::BlockGemmShape::WarpTile::at(number<2>{}));
                    // Widen before the divide so N*K does not overflow int32 for B tensors
                    // whose element count exceeds 2^31.
                    index_t kFlatN = static_cast<index_t>(static_cast<long_index_t>(N) *
                                                          static_cast<long_index_t>(K) / kFlatK);

                    return make_naive_tensor_descriptor(make_tuple(kFlatN, kFlatK),
                                                        make_tuple(kFlatK, 1),
                                                        number<GemmPipeline::GetVectorSizeB()>{},
                                                        number<1>{});
                }
                else
                {
                    return make_naive_tensor_descriptor(make_tuple(N, k_size),
                                                        make_tuple(stride, 1),
                                                        number<GemmPipeline::GetVectorSizeB()>{},
                                                        number<1>{});
                }
            }
        }
    }

    template <typename DLayout, index_t VectorSizeD>
    CK_TILE_DEVICE static auto
    MakeDefaultDTensorDescriptor(const index_t M, const index_t N, const index_t stride)
    {
        if constexpr(std::is_same_v<DLayout, tensor_layout::gemm::RowMajor>)
        {
            return make_naive_tensor_descriptor(
                make_tuple(M, N), make_tuple(stride, 1), number<VectorSizeD>{}, number<1>{});
        }
        else
        {
            return make_naive_tensor_descriptor(
                make_tuple(N, M), make_tuple(stride, 1), number<VectorSizeD>{}, number<1>{});
        }
    }

    CK_TILE_DEVICE static auto
    MakeDefaultETensorDescriptor(const index_t M, const index_t N, const index_t stride)
    {
        if constexpr(std::is_same_v<CLayout, tensor_layout::gemm::RowMajor>)
        {
            return make_naive_tensor_descriptor(make_tuple(M, N),
                                                make_tuple(stride, 1),
                                                number<EpiloguePipeline::GetVectorSizeC()>{},
                                                number<1>{});
        }
        else
        {
            return make_naive_tensor_descriptor(
                make_tuple(M, N), make_tuple(1, stride), number<1>{}, number<1>{});
        }
    }

    template <typename AsTensorDesc>
    CK_TILE_DEVICE static auto
    MakeABlockWindows(const std::array<const ADataType*, NumATensor>& as_ptr,
                      const AsTensorDesc& as_desc,
                      const index_t i_m)
    {
        // Route A through 64-bit global load/store when the large-tensor global path is active.
        [[maybe_unused]] constexpr bool kAGlobalLoad = UseLargeTensorGlobalLoad();

        // Step 1: Create tensor views
        const auto& as_tensor_view = generate_tuple(
            [&](auto i) {
                using AiDataType = remove_cvref_t<std::tuple_element_t<i.value, AsDataType>>;
                return make_tensor_view<address_space_enum::global,
                                        memory_operation_enum::set,
                                        amd_buffer_coherence_enum::coherence_default,
                                        kAGlobalLoad>(static_cast<const AiDataType*>(as_ptr[i]),
                                                      as_desc[i]);
            },
            number<NumATensor>{});

        // Step 2: Create padded views
        const auto& as_pad_view = generate_tuple(
            [&](auto i) {
                using AiLayout = remove_cvref_t<std::tuple_element_t<i.value, AsLayout>>;
                if constexpr(std::is_same_v<AiLayout, tensor_layout::gemm::RowMajor>)
                {
                    return pad_tensor_view(
                        as_tensor_view[i],
                        make_tuple(number<TilePartitioner::MPerBlock>{},
                                   number<TilePartitioner::KPerBlock>{}),
                        MakeBlockPadSequence<kAGlobalLoad, true, GemmPipeline::kPadK, true>());
                }
                else
                {
                    return pad_tensor_view(
                        as_tensor_view[i],
                        make_tuple(number<TilePartitioner::KPerBlock>{},
                                   number<TilePartitioner::MPerBlock>{}),
                        MakeBlockPadSequence<kAGlobalLoad, true, GemmPipeline::kPadM, false>());
                }
            },
            number<NumATensor>{});

        // Step 3: Create tile windows
        const auto& as_block_window = generate_tuple(
            [&](auto i) {
                using AiLayout = remove_cvref_t<std::tuple_element_t<i.value, AsLayout>>;
                if constexpr(std::is_same_v<AiLayout, tensor_layout::gemm::RowMajor>)
                {
                    return make_tile_window(as_pad_view[i],
                                            make_tuple(number<TilePartitioner::MPerBlock>{},
                                                       number<TilePartitioner::KPerBlock>{}),
                                            {i_m, 0});
                }
                else
                {
                    return make_tile_window(as_pad_view[i],
                                            make_tuple(number<TilePartitioner::KPerBlock>{},
                                                       number<TilePartitioner::MPerBlock>{}),
                                            {0, i_m});
                }
            },
            number<NumATensor>{});

        return as_block_window;
    }

    CK_TILE_DEVICE static auto
    MakeABlockWindows(const std::array<const ADataType*, NumATensor>& as_ptr,
                      const KernelArgs& kargs,
                      const index_t k_size,
                      const index_t i_m)
    {
        // Step 1: Create tensor descriptors for A tensors
        const auto& as_tensor_desc = generate_tuple(
            [&](auto i) {
                using AiLayout = remove_cvref_t<std::tuple_element_t<i.value, AsLayout>>;
                return MakeDefaultATensorDescriptor<AiLayout>(kargs.M, kargs.stride_As[i], k_size);
            },
            number<NumATensor>{});

        return MakeABlockWindows(as_ptr, as_tensor_desc, i_m);
    }

    template <typename BsTensorDesc>
    CK_TILE_DEVICE static auto
    MakeBBlockWindows(const std::array<const BDataType*, NumBTensor>& bs_ptr,
                      const BsTensorDesc& bs_desc,
                      const index_t i_n)
    {
        // Route B through 64-bit global load/store when the large-tensor global path is active.
        [[maybe_unused]] constexpr bool kBGlobalLoad = UseLargeTensorGlobalLoad();

        // Step 1: Create tensor views
        const auto& bs_tensor_view = generate_tuple(
            [&](auto i) {
                using BiDataType = remove_cvref_t<std::tuple_element_t<i.value, BsDataType>>;
                return make_tensor_view<address_space_enum::global,
                                        memory_operation_enum::set,
                                        amd_buffer_coherence_enum::coherence_default,
                                        kBGlobalLoad>(static_cast<const BiDataType*>(bs_ptr[i]),
                                                      bs_desc[i]);
            },
            number<NumBTensor>{});

        // Step 2: Create padded views
        const auto& bs_pad_view = generate_tuple(
            [&](auto i) {
                using BiLayout = remove_cvref_t<std::tuple_element_t<i.value, BsLayout>>;
                if constexpr(std::is_same_v<BiLayout, tensor_layout::gemm::ColumnMajor>)
                {
                    // ColumnMajor B is (N, K), so K is dim1; on the unmasked 64-bit global path
                    // it must also carry the pad guard or the reduction-loop tail read faults.
                    return pad_tensor_view(
                        bs_tensor_view[i],
                        make_tuple(number<TilePartitioner::NPerBlock>{},
                                   number<TilePartitioner::KPerBlock>{}),
                        MakeBlockPadSequence<kBGlobalLoad, true, GemmPipeline::kPadK, true>());
                }
                else
                {
                    return pad_tensor_view(
                        bs_tensor_view[i],
                        make_tuple(number<TilePartitioner::KPerBlock>{},
                                   number<TilePartitioner::NPerBlock>{}),
                        MakeBlockPadSequence<kBGlobalLoad, true, GemmPipeline::kPadN, false>());
                }
            },
            number<NumBTensor>{});

        // Step 3: Create tile windows
        const auto& bs_block_window = generate_tuple(
            [&](auto i) {
                using BiLayout = remove_cvref_t<std::tuple_element_t<i.value, BsLayout>>;
                if constexpr(GemmPipeline::Preshuffle)
                {
                    return make_tile_window(
                        bs_pad_view[i],
                        make_tuple(number<GemmPipeline::BlockGemmShape::flatNPerWarp>{},
                                   number<GemmPipeline::BlockGemmShape::flatKPerWarp>{}),
                        {static_cast<int>(i_n / GemmPipeline::BlockGemmShape::WarpTile::at(I1)),
                         0});
                }
                else
                {
                    if constexpr(std::is_same_v<BiLayout, tensor_layout::gemm::ColumnMajor>)
                    {
                        return make_tile_window(bs_pad_view[i],
                                                make_tuple(number<TilePartitioner::NPerBlock>{},
                                                           number<TilePartitioner::KPerBlock>{}),
                                                {i_n, 0});
                    }
                    else
                    {
                        return make_tile_window(bs_pad_view[i],
                                                make_tuple(number<TilePartitioner::KPerBlock>{},
                                                           number<TilePartitioner::NPerBlock>{}),
                                                {0, i_n});
                    }
                }
            },
            number<NumBTensor>{});

        return bs_block_window;
    }

    CK_TILE_DEVICE static auto
    MakeBBlockWindows(const std::array<const BDataType*, NumBTensor>& bs_ptr,
                      const KernelArgs& kargs,
                      const index_t k_size,
                      const index_t i_n)
    {
        const auto& bs_tensor_desc = generate_tuple(
            [&](auto i) {
                using BiLayout = remove_cvref_t<std::tuple_element_t<i.value, BsLayout>>;
                return MakeDefaultBTensorDescriptor<BiLayout>(
                    kargs.N, kargs.K, kargs.stride_Bs[i], k_size);
            },
            number<NumBTensor>{});

        return MakeBBlockWindows(bs_ptr, bs_tensor_desc, i_n);
    }

    template <typename DsTensorDesc>
    CK_TILE_DEVICE static auto MakeDBlockWindows(const std::array<const void*, NumDTensor>& ds_ptr,
                                                 const DsTensorDesc& ds_desc,
                                                 const index_t i_m,
                                                 const index_t i_n)
    {
        // Route Ds through 64-bit global load/store when the large-tensor global path is active.
        [[maybe_unused]] constexpr bool kDGlobalLoad = UseLargeTensorGlobalLoad();
        // TDM pipelines run with kPadM/kPadN = false (TDM clips A/B/E in hardware), but D tensors
        // are still read with regular tile loads in the epilogue. The TDM path only accepts
        // row-major D, so force the contiguous (N) pad: a partial N tile then reads zeros instead
        // of running past the row end into the next row. Rows past M are already outside the
        // buffer range and read as zero. Only TDM kernels with Ds are affected.
        constexpr bool kTdmD  = has_skip_check_valid_launch_params::value && NumDTensor > 0;
        constexpr bool kPadDN = GemmPipeline::kPadN || kTdmD;

        // Step 1: Create tensor views
        const auto& ds_tensor_view = generate_tuple(
            [&](auto i) {
                using DDataType_ = remove_cvref_t<std::tuple_element_t<i.value, DsDataType>>;
                return make_tensor_view<address_space_enum::global,
                                        memory_operation_enum::set,
                                        amd_buffer_coherence_enum::coherence_default,
                                        kDGlobalLoad>(static_cast<const DDataType_*>(ds_ptr[i]),
                                                      ds_desc[i]);
            },
            number<NumDTensor>{});

        // Step 2: Create padded views
        const auto& ds_pad_view = generate_tuple(
            [&](auto i) {
                using DiLayout = remove_cvref_t<std::tuple_element_t<i.value, DsLayout>>;
                if constexpr(std::is_same_v<DiLayout, tensor_layout::gemm::RowMajor>)
                {
                    return pad_tensor_view(
                        ds_tensor_view[i],
                        make_tuple(number<TilePartitioner::MPerBlock>{},
                                   number<TilePartitioner::NPerBlock>{}),
                        MakeBlockPadSequence<kDGlobalLoad, true, kPadDN, false>());
                }
                else
                {
                    return pad_tensor_view(
                        ds_tensor_view[i],
                        make_tuple(number<TilePartitioner::NPerBlock>{},
                                   number<TilePartitioner::MPerBlock>{}),
                        MakeBlockPadSequence<kDGlobalLoad, true, GemmPipeline::kPadM, false>());
                }
            },
            number<NumDTensor>{});

        // Step 3: Create tile windows
        const auto& ds_block_window = generate_tuple(
            [&](auto i) {
                using DiLayout = remove_cvref_t<std::tuple_element_t<i.value, DsLayout>>;
                if constexpr(std::is_same_v<DiLayout, tensor_layout::gemm::RowMajor>)
                {
                    return make_tile_window(ds_pad_view[i],
                                            make_tuple(number<TilePartitioner::MPerBlock>{},
                                                       number<TilePartitioner::NPerBlock>{}),
                                            {i_m, i_n});
                }
                else
                {
                    return make_tile_window(ds_pad_view[i],
                                            make_tuple(number<TilePartitioner::NPerBlock>{},
                                                       number<TilePartitioner::MPerBlock>{}),
                                            {i_n, i_m});
                }
            },
            number<NumDTensor>{});

        return ds_block_window;
    }

    CK_TILE_DEVICE static auto MakeDBlockWindows(const std::array<const void*, NumDTensor>& ds_ptr,
                                                 const KernelArgs& kargs,
                                                 const index_t i_m,
                                                 const index_t i_n)
    {
        const auto& ds_tensor_desc = generate_tuple(
            [&](auto i) {
                using DiLayout = remove_cvref_t<std::tuple_element_t<i.value, DsLayout>>;
                return MakeDefaultDTensorDescriptor<DiLayout, EpiloguePipeline::GetVectorSizeD(i)>(
                    kargs.M, kargs.N, kargs.stride_Ds[i]);
            },
            number<NumDTensor>{});

        return MakeDBlockWindows(ds_ptr, ds_tensor_desc, i_m, i_n);
    }

    template <memory_operation_enum DstInMemOp = memory_operation_enum::set, typename ETensorDesc>
    CK_TILE_DEVICE static auto MakeCBlockWindows(
        EDataType* e_ptr,
        const index_t i_m,
        const index_t i_n,
        const ETensorDesc& e_desc) // Argument order differs from A,B,D to disambiguate overloads
    {
        // Route C through 64-bit global load/store when the large-tensor global path is active.
        [[maybe_unused]] constexpr bool kCGlobalLoad = UseLargeTensorGlobalLoad();

        // Step 1: Create tensor view for E/C tensor
        const auto& e_tensor_view = make_tensor_view<address_space_enum::global,
                                                     DstInMemOp,
                                                     amd_buffer_coherence_enum::coherence_default,
                                                     kCGlobalLoad>(e_ptr, e_desc);

        // For bf16_t and atomic_add global_atomic_add is used instead of buffer_atomic_add
        // Add padding for not contiguous dim due to the lack of OOB check
        constexpr bool pad_not_contiguous_dim =
            std::is_same_v<EDataType, bf16_t> && DstInMemOp == memory_operation_enum::atomic_add;

        // The 64-bit global path is likewise unmasked, so it needs the same guard.
        constexpr bool pad_leading_dim =
            pad_not_contiguous_dim ||
            (kCGlobalLoad && (!kPipelineExactPadMN || GemmPipeline::kPadM));

        // Step 2: Create padded view
        const auto& e_pad_view = [&]() {
            if constexpr(std::is_same_v<CLayout, tensor_layout::gemm::RowMajor>)
            {
                return pad_tensor_view(
                    e_tensor_view,
                    make_tuple(number<TilePartitioner::MPerBlock>{},
                               number<TilePartitioner::NPerBlock>{}),
                    MakeBlockPadSequence<pad_leading_dim, true, GemmPipeline::kPadN, false>());
            }
            else
            {
                return pad_tensor_view(
                    e_tensor_view,
                    make_tuple(number<TilePartitioner::MPerBlock>{},
                               number<TilePartitioner::NPerBlock>{}),
                    MakeBlockPadSequence<pad_leading_dim, false, GemmPipeline::kPadM, false>());
            }
        }();

        // Step 3: Create tile window
        auto e_block_window = make_tile_window(
            e_pad_view,
            make_tuple(number<TilePartitioner::MPerBlock>{}, number<TilePartitioner::NPerBlock>{}),
            {i_m, i_n});

        return e_block_window;
    }

    template <memory_operation_enum DstInMemOp = memory_operation_enum::set>
    CK_TILE_DEVICE static auto MakeCBlockWindows(EDataType* e_ptr,
                                                 const KernelArgs& kargs,
                                                 const index_t i_m,
                                                 const index_t i_n)
    {

        const auto& e_tensor_desc = MakeDefaultETensorDescriptor(kargs.M, kargs.N, kargs.stride_E);
        return MakeCBlockWindows<DstInMemOp>(e_ptr, i_m, i_n, e_tensor_desc);
    }

    /// Stands in for the barrier token when the pipeline uses no named barriers.
    struct NoBarriers
    {
    };

    /// @brief Collective, once per launch: each tile must leave the barriers at rest for the next.
    CK_TILE_DEVICE static auto InitBarriers()
    {
        if constexpr(std::is_void_v<barrier_pipeline>)
        {
            return NoBarriers{};
        }
        else
        {
            return barrier_pipeline::template init<SelfType>();
        }
    }

    /**
     * @brief Runs single GEMM problem cooperatively by whole workgroup.
     *
     * @param as_ptr input As pointer
     * @param bs_ptr input Bs pointer
     * @param ds_ptr input Ds pointer
     * @param e_ptr output E pointer
     * @param smem_ptr The start memory pointer of the shared memory block.
     * @param kargs GEMM kernel arguments
     * @param splitk_batch_offset splitk_batch_offset Utility structure used to calculate k batch.
     * @param block_idx_m The GEMM's output M dimension tile index processed by this workgroup.
     * @param block_idx_n The GEMM's output N dimension tile index processed by this workgroup.
     * @param barriers The token from InitBarriers(); may be omitted without named barriers.
     *
     */
    template <typename BarrierToken = NoBarriers>
    CK_TILE_DEVICE static void RunGemm(const std::array<const ADataType*, NumATensor>& as_ptr,
                                       const std::array<const BDataType*, NumBTensor>& bs_ptr,
                                       const std::array<const void*, NumDTensor>& ds_ptr,
                                       EDataType* e_ptr,
                                       void* smem_ptr,
                                       const KernelArgs& kargs,
                                       const SplitKBatchOffset& splitk_batch_offset,
                                       const index_t block_idx_m,
                                       const index_t block_idx_n,
                                       const BarrierToken barriers = {})
    {
        static_assert(std::is_same_v<BarrierToken, decltype(InitBarriers())>,
                      "pass RunGemm the token from InitBarriers(); only pipelines without named "
                      "barriers may omit it");

        // cluster launch GridDim is aligned to clusterDim, need to skip out-of-bound blocks
        if constexpr(ClusterLaunch)
        {
            if(block_idx_m >= kargs.M || block_idx_n >= kargs.N)
                return;
        }
        // Create block windows using specialized methods
        const auto& as_block_window =
            MakeABlockWindows(as_ptr, kargs, splitk_batch_offset.splitted_k, block_idx_m);
        const auto& bs_block_window =
            MakeBBlockWindows(bs_ptr, kargs, splitk_batch_offset.splitted_k, block_idx_n);
        const auto& ds_block_window = MakeDBlockWindows(ds_ptr, kargs, block_idx_m, block_idx_n);

        const index_t num_loop =
            amd_wave_read_first_lane(TilePartitioner::GetLoopNum(splitk_batch_offset.splitted_k));

        // Run GEMM cooperatively by whole workgroup.
        const auto& c_block_tile = RunGemmPipeline<GemmPipeline>(as_block_window,
                                                                 AElementWise{},
                                                                 bs_block_window,
                                                                 BElementWise{},
                                                                 num_loop,
                                                                 smem_ptr,
                                                                 barriers);

        const index_t k_batch = amd_wave_read_first_lane(kargs.k_batch);
        // Run Epilogue Pipeline
        if(k_batch == 1)
        {
            RunWaveletAwareEpilogue<GemmPipeline, EpiloguePipeline>([&]() {
                auto c_block_window = MakeCBlockWindows<memory_operation_enum::set>(
                    e_ptr, kargs, block_idx_m, block_idx_n);
                EpiloguePipeline{}(c_block_window, c_block_tile, ds_block_window, smem_ptr);
            });
        }
        else
        {
            // IsSupportedArgument rejects k_batch != 1 whenever EpilogueSupportsSplitK is false,
            // ahead of the skipCheckValidLaunchParams short-circuit, so no pipeline can opt out of
            // that rejection. This cannot be a static_assert -- it is a runtime `if` on k_batch, so
            // both arms are compiled for every epilogue, including a TDM epilogue, which cannot
            // accumulate (SupportsSplitK == false) yet is correct and fully supported at
            // k_batch == 1.
            if constexpr(EpilogueSupportsSplitK)
            {
                RunWaveletAwareEpilogue<GemmPipeline, EpiloguePipeline>([&]() {
                    auto c_block_window = MakeCBlockWindows<memory_operation_enum::atomic_add>(
                        e_ptr, kargs, block_idx_m, block_idx_n);
                    EpiloguePipeline{}(c_block_window, c_block_tile, ds_block_window, smem_ptr);
                });
            }
            else
            {
                // This epilogue has no split-K store path, so reaching here means the caller
                // bypassed IsSupportedArgument -- the kernel is directly instantiable and that
                // check is advisory. Abort rather than return having written no C: a silent empty
                // output is indistinguishable downstream from a correct run. Costs nothing, the
                // k_batch == 1 wave never reaches this block and the ISA for that path is
                // byte-identical with and without the trap. s_trap raises a queue abort the
                // runtime reports as an exception; it is not a hang and needs no device reset.
                __builtin_trap();
            }
        }
    }

    CK_TILE_DEVICE static auto
    GetTileCoordinates(const KernelArgs& kargs) -> tuple<index_t, index_t>
    {
        if constexpr(kPartitionerGrid2D)
        {
            // The workgroup ids are wave-uniform already: amd_wave_read_first_lane would hide
            // from LLVM that the tile origin is a multiple of the tile.
            const auto [tile_m, tile_n] = TilePartitioner{kargs.M, kargs.N}.GetOutputTileIndex(
                static_cast<index_t>(blockIdx.x), static_cast<index_t>(blockIdx.y));
            return make_tuple(tile_m * TilePartitioner::MPerBlock,
                              tile_n * TilePartitioner::NPerBlock);
        }
        else
        {
            index_t iM, iN;

            if constexpr(ClusterLaunch)
            {
                // Cluster launch: use 2D block indexing
                const auto blockIdX = amd_wave_read_first_lane(blockIdx.x);
                const auto blockIdY = amd_wave_read_first_lane(blockIdx.y);
                const auto [tile_m, tile_n] =
                    TilePartitioner{kargs.M, kargs.N}.GetOutputTileIndex(blockIdX, blockIdY);
                iM = tile_m;
                iN = tile_n;
            }
            else
            {
                // Regular launch: use 1D block indexing
                const auto blockId = amd_wave_read_first_lane(blockIdx.x);
                const auto [tile_m, tile_n] =
                    TilePartitioner{kargs.M, kargs.N}.GetOutputTileIndex(blockId);
                iM = tile_m;
                iN = tile_n;
            }

            const index_t i_m = amd_wave_read_first_lane(iM * TilePartitioner::MPerBlock);
            const index_t i_n = amd_wave_read_first_lane(iN * TilePartitioner::NPerBlock);

            return make_tuple(i_m, i_n);
        }
    }

    // Helper functions for persistent kernel with cluster support
    CK_TILE_DEVICE static auto GetBlockId() -> index_t
    {
        if constexpr(ClusterLaunch)
        {
            // For 2D cluster launch: convert 2D block index to 1D
            const auto blockIdX = amd_wave_read_first_lane(blockIdx.x);
            const auto blockIdY = amd_wave_read_first_lane(blockIdx.y);
            const auto gridDimX = amd_wave_read_first_lane(gridDim.x);
            return blockIdY * gridDimX + blockIdX;
        }
        else
        {
            // For 1D regular launch
            return amd_wave_read_first_lane(get_block_id());
        }
    }

    CK_TILE_DEVICE static auto GetGridSize() -> index_t
    {
        if constexpr(ClusterLaunch)
        {
            // For 2D cluster launch: total blocks = gridDim.x * gridDim.y
            return amd_wave_read_first_lane(gridDim.x * gridDim.y);
        }
        else
        {
            // For 1D regular launch
            return amd_wave_read_first_lane(get_grid_size());
        }
    }

    // Helper to get total number of tiles, handling both dim3 and index_t return types
    template <typename... Args>
    CK_TILE_HOST_DEVICE static auto GetNumTiles(Args&&... args) -> index_t
    {
        auto grid_size = TilePartitioner::GridSize(std::forward<Args>(args)...);

        using GridSizeType = decltype(grid_size);

        if constexpr(std::is_same_v<GridSizeType, dim3>)
        {
            // GridSize returns dim3: compute total tiles as x * y * z
            return amd_wave_read_first_lane(grid_size.x * grid_size.y * grid_size.z);
        }
        else
        {
            // GridSize returns scalar (index_t): use directly
            return amd_wave_read_first_lane(grid_size);
        }
    }

    // Non-persistent kernel entry point
    template <bool U = !PersistentKernel, typename = std::enable_if_t<U>, typename KArgs>
    CK_TILE_DEVICE void operator()(KArgs kargs) const
    {
        const auto [i_m, i_n] = GetTileCoordinates(kargs);

        const SplitKBatchOffset splitk_batch_offset(kargs);

        // options
        std::array<const ADataType*, NumATensor> as_ptr;
        static_for<0, NumATensor, 1>{}([&](auto i) {
            as_ptr[i] = static_cast<const ADataType*>(kargs.as_ptr[i]) +
                        splitk_batch_offset.as_k_split_offset[i] / APackedSize;
        });

        std::array<const BDataType*, NumBTensor> bs_ptr;
        static_for<0, NumBTensor, 1>{}([&](auto i) {
            if constexpr(GemmPipeline::Preshuffle)
            {
                // The preshuffle (flat-B) path applies the per-split K offset to the flat
                // window origin in when creating the window; bs_k_split_offset is derived from
                // the logical B stride and would mis-offset the flat buffer.
                bs_ptr[i] = static_cast<const BDataType*>(kargs.bs_ptr[i]);
            }
            else
            {
                bs_ptr[i] = static_cast<const BDataType*>(kargs.bs_ptr[i]) +
                            splitk_batch_offset.bs_k_split_offset[i] / BPackedSize;
            }
        });

        // Calculate output offset from tile partitioner and apply to output pointer
        EDataType* e_ptr = static_cast<EDataType*>(kargs.e_ptr);
        if constexpr(has_tile_partitioner_output_offset)
        {
            // Wave-uniform, like every other blockIdx read in this file: e_ptr feeds
            // make_wave_buffer_resource, whose 128-bit descriptor must live in SGPRs. Leaving it
            // in VGPRs forces a readfirstlane -- or a waterfall -- at the descriptor build, in the
            // most register-pressure-sensitive part of the kernel.
            const auto k_id = amd_wave_read_first_lane(static_cast<index_t>(blockIdx.z));
            e_ptr += TilePartitioner::GetOutputOffset(kargs, k_id);
        }

        // allocate LDS
        __shared__ char smem_ptr[GetSmemSize()];

        // SelfType may hide RunGemm with 9 parameters, so only barrier pipelines add a token.
        if constexpr(std::is_void_v<barrier_pipeline>)
        {
            SelfType::RunGemm(as_ptr,
                              bs_ptr,
                              kargs.ds_ptr,
                              e_ptr,
                              smem_ptr,
                              kargs,
                              splitk_batch_offset,
                              i_m,
                              i_n);
        }
        else
        {
            SelfType::RunGemm(as_ptr,
                              bs_ptr,
                              kargs.ds_ptr,
                              e_ptr,
                              smem_ptr,
                              kargs,
                              splitk_batch_offset,
                              i_m,
                              i_n,
                              InitBarriers());
        }
    }

    // Persistent kernel entry point
    template <bool U   = PersistentKernel,
              typename = std::enable_if_t<U>,
              typename = void,
              typename KArgs>
    CK_TILE_DEVICE void operator()(KArgs kargs) const
    {
        const auto grid_size = GetGridSize();
        const auto num_tiles = GetNumTiles(kargs.M, kargs.N);
        const auto num_work  = amd_wave_read_first_lane(num_tiles * kargs.k_batch);
        auto block_id        = GetBlockId();
        const auto barriers  = InitBarriers();

        while(block_id < num_work)
        {
            // Orders the last tile's LDS reads before this tile's writes; epilogues retire them.
            s_waitcnt_barrier();
            const auto tile_idx = amd_wave_read_first_lane(block_id % num_tiles);
            const auto [iM, iN] = TilePartitioner{kargs.M, kargs.N}.GetOutputTileIndex(tile_idx);
            // Apply pivot to M tile index first, then use the same pivoted index
            // for both data-tile selection and chunk-signal wait.
            auto iM_eff = amd_wave_read_first_lane(iM);

            if(kargs.async_input_scheduler.chunk_signals != nullptr)
            {
                const auto tile_idx_pivot =
                    amd_wave_read_first_lane(kargs.async_input_scheduler.tile_idx_pivot_m);
                const auto tiles_m = amd_wave_read_first_lane(
                    integer_divide_ceil(kargs.M, TilePartitioner::MPerBlock));
                if(tiles_m > 0)
                {
                    iM_eff = amd_wave_read_first_lane((iM_eff + tile_idx_pivot) % tiles_m);
                }
            }

            const index_t i_m = amd_wave_read_first_lane(iM_eff * TilePartitioner::MPerBlock);
            const index_t i_n = amd_wave_read_first_lane(iN * TilePartitioner::NPerBlock);

            // Synchronize with producer to ensure input data is ready before processing tile
            if(kargs.async_input_scheduler.chunk_signals != nullptr)
            {
                const auto tiles_per_chunk =
                    amd_wave_read_first_lane(kargs.async_input_scheduler.tiles_per_chunk_m);
                const auto num_chunks =
                    amd_wave_read_first_lane(kargs.async_input_scheduler.num_chunks);
                if(tiles_per_chunk > 0 && num_chunks > 0)
                {
                    // Pivot allows rotating chunk assignments for load balancing
                    const auto chunk_idx =
                        amd_wave_read_first_lane((iM_eff / tiles_per_chunk) % num_chunks);
                    workgroup_barrier chunk_barrier(kargs.async_input_scheduler.chunk_signals);
                    chunk_barrier.wait_eq_wave(/*value=*/1, /*offset=*/chunk_idx);
                }
            }

            // Get the SplitK offset for this block. Named k_id, not k_batch: this is the split
            // INDEX, while kargs.k_batch is the split COUNT, and GetOutputOffset below reads both.
            const auto k_id = amd_wave_read_first_lane(block_id / num_tiles);
            const SplitKBatchOffset splitk_batch_offset(kargs, k_id);

            std::array<const ADataType*, NumATensor> as_ptr;
            static_for<0, NumATensor, 1>{}([&](auto i) {
                as_ptr[i] = static_cast<const ADataType*>(kargs.as_ptr[i]) +
                            splitk_batch_offset.as_k_split_offset[i] / APackedSize;
            });

            std::array<const BDataType*, NumBTensor> bs_ptr;
            static_for<0, NumBTensor, 1>{}([&](auto i) {
                bs_ptr[i] = static_cast<const BDataType*>(kargs.bs_ptr[i]) +
                            splitk_batch_offset.bs_k_split_offset[i] / BPackedSize;
            });

            // Calculate output offset from tile partitioner and apply to output pointer
            EDataType* e_ptr = static_cast<EDataType*>(kargs.e_ptr);
            if constexpr(has_tile_partitioner_output_offset)
            {
                e_ptr += TilePartitioner::GetOutputOffset(kargs, k_id);
            }

            // allocate LDS
            __shared__ char smem_ptr[GetSmemSize()];
            // Run the GEMM; SelfType may hide RunGemm with 9 parameters.
            if constexpr(std::is_void_v<barrier_pipeline>)
            {
                SelfType::RunGemm(as_ptr,
                                  bs_ptr,
                                  kargs.ds_ptr,
                                  e_ptr,
                                  smem_ptr,
                                  kargs,
                                  splitk_batch_offset,
                                  i_m,
                                  i_n);
            }
            else
            {
                SelfType::RunGemm(as_ptr,
                                  bs_ptr,
                                  kargs.ds_ptr,
                                  e_ptr,
                                  smem_ptr,
                                  kargs,
                                  splitk_batch_offset,
                                  i_m,
                                  i_n,
                                  barriers);
            }

            // Advance to the next work item
            block_id += grid_size;
            if(block_id >= num_work)
            {
                break;
            }
        }
    }
};
} // namespace ck_tile
