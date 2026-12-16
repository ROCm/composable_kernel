// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck/utility/common_header.hpp"
#include "ck/tensor_description/tensor_descriptor.hpp"
#include "ck/tensor_description/tensor_descriptor_helper.hpp"
#include "ck/tensor_description/cluster_descriptor.hpp"
#include "ck/utility/math.hpp"

namespace ck {

// A descriptor is plain for the TDM if every coordinate of the tensor is valid (no transform that
// can map an index to an invalid lower index: no padding, no convolution transform that poisons the
// padding rows): the instruction detects the out of bounds accesses from the dimensions and the
// origin of the tile. Otherwise the validity of every row has to be checked and the rows are loaded
// in gather mode.
template <typename Desc>
struct is_plain_tdm_descriptor;

template <typename Transforms,
          typename LowerDimensionIdss,
          typename UpperDimensionIdss,
          typename VisibleDimensionIds,
          typename ElementSpaceSize>
struct is_plain_tdm_descriptor<TensorDescriptor<Transforms,
                                                LowerDimensionIdss,
                                                UpperDimensionIdss,
                                                VisibleDimensionIds,
                                                ElementSpaceSize>>
{
    template <typename... Ts>
    static constexpr bool all_valid(Tuple<Ts...>)
    {
        return (remove_cvref_t<Ts>::IsValidUpperIndexAlwaysMappedToValidLowerIndex() && ...);
    }
    static constexpr bool value = all_valid(Transforms{});
};

template <typename Desc>
inline constexpr bool is_plain_tdm_descriptor_v =
    is_plain_tdm_descriptor<remove_cvref_t<Desc>>::value;

namespace detail {

// TDM configuration with the LDS padding: PadInterval and PadAmount are in bytes (0 disables the
// padding), encoded according to the ISA.
template <index_t PadInterval, index_t PadAmount>
__device__ constexpr TDMConfig MakeTdmPadConfig()
{
    TDMConfig tdm_config{};
    if constexpr((PadInterval > 0) && (PadAmount > 0))
    {
        // ISA based restrictions
        static_assert(PadAmount % 4 == 0, "PadAmount must be in dword unit");
        static_assert(PadAmount >= 4 && PadAmount <= 512,
                      "PadAmount must be between 1 and 128 dwords");
        static_assert(PadInterval % 4 == 0, "PadInterval must be in dword unit");
        static_assert(PadInterval >= 8 && PadInterval <= 1024,
                      "PadInterval must be between 2 and 256 dwords");
        static_assert(math::is_power_of_two_integer(PadInterval / 4),
                      "PadInterval dwords must be power of two");

        tdm_config.pad_enable              = true;
        tdm_config.pad_config.pad_interval = math::integer_log2_exact<PadInterval / 4>() - 1;
        tdm_config.pad_config.pad_amount   = PadAmount / 4 - 1;
    }
    return tdm_config;
}

// The source is a global memory buffer and the destination an LDS buffer of the data types of the
// transfer
template <typename SrcBuffer, typename DstBuffer, typename SrcData, typename DstData>
__device__ constexpr void CheckTdmBuffers()
{
    static_assert(SrcBuffer::GetAddressSpace() == AddressSpaceEnum::Global,
                  "Source data must come from a global memory buffer.");
    static_assert(DstBuffer::GetAddressSpace() == AddressSpaceEnum::Lds,
                  "Destination data must be stored in an LDS memory buffer.");
    static_assert(ck::is_same_v<remove_cvref_t<typename SrcBuffer::type>, remove_cvref_t<SrcData>>,
                  "SrcBuffer and SrcData data types must be consistent.");
    static_assert(ck::is_same_v<remove_cvref_t<typename DstBuffer::type>, remove_cvref_t<DstData>>,
                  "DstBuffer and DstData data types must be consistent.");
}

template <typename ThreadGroup,
          typename BlockSliceLengths,
          typename ThreadClusterArrangeOrder,
          typename SrcData,
          typename DstData,
          typename SrcDesc,
          typename DstDesc,
          index_t PadInterval,
          index_t PadAmount>
struct ThreadGroupTensorSliceTransfer_TDM_Plain
{
    // Note:
    //  - ThreadGroup must have GetNumWaves and GetWaveId static methods
    //  - BlockSliceLengths defines the box dims of loading tile (see ISA)
    //  - ThreadClusterArrangeOrder defines the dimensions order. Slowest dimension is split between
    //  waves in
    //    ThreadGroup. This is currently not exposed to user but might changed in the future if
    //    needed. Note that ThreadClusterArrangeOrder maps new to old dimensions so the slowest one
    //    is always the first on in the sequence.
    //  - SrcDesc must not have padding tranforms but keep the real dimensions (or results might be
    //  wrong).
    //    The OOB checks are supported by the instructions. The tensor dimensions are update after
    //    moving the tile so the instruction will correctly detect OOB loads.
    //  - PadInterval and PadAmount are defined according to ISA and they must be provided in bytes
    //  units.

    static constexpr index_t nDim = remove_reference_t<SrcDesc>::GetNumOfDimension();
    static_assert(1 <= nDim && nDim <= 5, "TDM supports tensor rank in [1, 5].");
    static_assert(BlockSliceLengths::Size() == nDim,
                  "Block slice lengths must match the tensor rank.");
    static_assert(ThreadClusterArrangeOrder::Size() == nDim,
                  "Thread cluster arrange order must match the tensor rank.");
    static_assert(is_valid_sequence_map<ThreadClusterArrangeOrder>::value,
                  "Thread cluster arrange order must be a dimension permutation.");
    static_assert(nDim == remove_cvref_t<SrcDesc>::GetNumOfDimension() &&
                      nDim == remove_cvref_t<DstDesc>::GetNumOfDimension(),
                  "Inconsistent number of dimensions across src and dst descriptors.");
    static_assert(ck::is_same_v<SrcData, DstData>,
                  "Direct load transfer does not support datatypes conversion. Source and "
                  "destination data types must be the same.");
    using Index = MultiIndex<nDim>;

    static __device__ constexpr bool UseTdmInst() { return true; }

    using SrcCoord = decltype(make_tensor_coordinate(SrcDesc{}, Index{}));
    using DstCoord = decltype(make_tensor_coordinate(DstDesc{}, Index{}));

    using SrcCoordStep = decltype(make_tensor_coordinate_step(SrcDesc{}, Index{}));
    using DstCoordStep = decltype(make_tensor_coordinate_step(DstDesc{}, Index{}));

    static constexpr auto I0                  = Number<0>{};
    static constexpr auto wave_split_dim      = ThreadClusterArrangeOrder{}.At(I0);
    static constexpr auto block_slice_lengths = BlockSliceLengths{};
    static constexpr index_t wave_num         = ThreadGroup::GetNumWaves();
    static_assert(block_slice_lengths[wave_split_dim] % wave_num == 0,
                  "Block slowest dimension must be divisible by number of waves.");
    static constexpr auto wave_box_dims_ = []() {
        Array<uint16_t, nDim> dims{};
        static_for<0, nDim, 1>{}([&](auto i) {
            if constexpr(i == wave_split_dim)
            {
                dims(i) = static_cast<uint16_t>(block_slice_lengths[i] / wave_num);
            }
            else
            {
                dims(i) = static_cast<uint16_t>(block_slice_lengths[i]);
            }
        });
        return dims;
    }();
    static constexpr auto tdm_wave_box_dims_ = []() {
        Array<uint16_t, nDim> dims{};
        static_for<0, nDim, 1>{}([&](auto i) {
            constexpr index_t ck_i = ThreadClusterArrangeOrder{}.At(Number<nDim - 1 - i>{});
            dims(i)                = wave_box_dims_[ck_i];
        });
        return dims;
    }();

    __device__ constexpr ThreadGroupTensorSliceTransfer_TDM_Plain(
        const SrcDesc& src_desc,
        const Index& src_block_slice_origin,
        const DstDesc& dst_desc,
        const Index& dst_block_slice_origin)
    {
        // Origin of src and dst per wave
        auto wave_id = amd_wave_read_first_lane(ThreadGroup::GetWaveId());

        Index wave_data_idx_begin{};
        static_for<0, nDim, 1>{}([&](auto i) {
            if constexpr(i == wave_split_dim)
            {
                wave_data_idx_begin(i) = wave_id * (block_slice_lengths[i] / wave_num);
            }
            else
            {
                wave_data_idx_begin(i) = 0;
            }
        });

        SetSrcSliceOrigin(src_desc, src_block_slice_origin + wave_data_idx_begin);
        SetDstSliceOrigin(dst_desc, dst_block_slice_origin + wave_data_idx_begin);

        // Store tensor dims in TDM order (reversed from arrange order).
        PrecomputeIdx(src_desc);

        // Store tensor global strides in TDM order (reversed from arrange order).
        const auto zero_idx = []() {
            Index idx{};
            static_for<0, nDim, 1>{}([&](auto i) { idx(i) = 0; });
            return idx;
        }();

        const auto src_base_offset = src_desc.CalculateOffset(zero_idx);

        static_for<0, nDim, 1>{}([&](auto i) {
            if constexpr(i + 1 < nDim)
            {
                Index unit_idx{};
                constexpr index_t ck_i = ThreadClusterArrangeOrder{}.At(Number<nDim - 2 - i>{});
                static_for<0, nDim, 1>{}(
                    [&](auto j) { unit_idx(j) = j == Number<ck_i>{} ? 1 : 0; });
                global_strides_[i] =
                    static_cast<uint64_t>(src_desc.CalculateOffset(unit_idx) - src_base_offset);
            }
            else
            {
                global_strides_[i] = 0;
            }
        });
    }

    __device__ void SetSrcSliceOrigin(const SrcDesc& src_desc, const Index& src_slice_origin_idx)
    {
        src_coord_        = make_tensor_coordinate(src_desc, src_slice_origin_idx);
        src_slice_origin_ = src_slice_origin_idx;
    }

    __device__ void SetDstSliceOrigin(const DstDesc& dst_desc, const Index& dst_slice_origin_idx)
    {
        dst_coord_        = make_tensor_coordinate(dst_desc, dst_slice_origin_idx);
        dst_slice_origin_ = dst_slice_origin_idx;
    }

    __device__ void ResetDstSliceWindow(const DstDesc& dst_desc)
    {
        dst_coord_ = make_tensor_coordinate(dst_desc, dst_slice_origin_);
    }

    __device__ void PrecomputeIdx(const SrcDesc& src_desc)
    {
        // For OOB check we need to update the tensor dimensions after moving the tile
        static_for<0, nDim, 1>{}([&](auto i) {
            constexpr index_t ck_i = ThreadClusterArrangeOrder{}.At(Number<nDim - 1 - i>{});
            tensor_dims_[i]        = static_cast<uint32_t>(math::max(
                0, src_desc.GetLength(Number<ck_i>{}) - src_slice_origin_[Number<ck_i>{}]));
        });
    }

    template <typename SrcBuffer, typename DstBuffer>
    __device__ void Load(const SrcBuffer& src_buf, const DstDesc&, DstBuffer& dst_buf)
    {
        detail::CheckTdmBuffers<SrcBuffer, DstBuffer, SrcData, DstData>();

        // load one wave tile with a single TDM instruction
        // (we might add more flexibility and expose this to the user later on)
        // tensor_dims_ describe the full source tensor shape.
        // wave_box_dims_ describe the tile shape loaded by this wave.
        // Pad encoding based on ISA document
        const TDMConfig tdm_config = detail::MakeTdmPadConfig<PadInterval, PadAmount>();

        src_buf.template TdmCopyToLds<nDim, remove_cvref_t<decltype(dst_buf)>>(
            dst_buf,
            src_coord_.GetOffset(),
            dst_coord_.GetOffset(),
            tensor_dims_,
            global_strides_,
            tdm_wave_box_dims_.mData,
            tdm_config);
    }

    __device__ void MoveSrcSliceWindow(const SrcDesc& src_desc, const Index& step)
    {
        src_slice_origin_ = src_slice_origin_ + step;
        src_coord_        = make_tensor_coordinate(src_desc, src_slice_origin_);
    }

    private:
    SrcCoord src_coord_;
    DstCoord dst_coord_;
    Index src_slice_origin_;
    Index dst_slice_origin_;
    uint32_t tensor_dims_[nDim];
    uint64_t global_strides_[nDim];
};

// TDM transfer in gather mode, for the operands whose descriptor is not a plain strided one (the
// im2col matrices A of a forward convolution and of a backward data convolution, B of a backward
// weight convolution).
//
// SrcDesc is the [GemmM, GemmK] descriptor made by
// TransformConvFwdToGemm::MakeADescriptorWithCustomTransform_M_K (or any descriptor of an operand
// that is gathered row by row). One tensor_load_to_lds in gather mode loads 8 rows of the A tile,
// each row being the KPerBlock contiguous elements that start at the element offset of the row, so
// the instruction is given the 8 element offsets. The row pitch of the gather is set to one
// element, so a row index is directly the element offset of the source tensor descriptor (no pixel
// arithmetic, no assumption on the layout of the input apart from the channels being contiguous). A
// row whose coordinate is not valid (convolution padding, GEMM padding) gets an out of bounds row
// index and the instruction zero fills it.
//
// Restrictions: element offsets are below 2^31 (descriptors smaller than 2GB); the KPerBlock
// elements of a row are contiguous in memory (for the conv A matrix: channel stride 1 and C %
// KPerBlock == 0, checked on the host by the device op).
//
// Unlike the plain transfer, the dimensions of the tensor are not updated when the window moves:
// the validity of a row is given by the descriptor (padding, GEMM padding) from the coordinate of
// its first element, and the instruction does not clip the elements of a row (the tensor dimension
// is the tile width). So the validity must not change inside the KPerBlock contiguous elements of
// a row: all of them are valid or none of them is. This holds for the convolution matrices
// because the validity depends on the pixel and on the filter tap, which is constant inside a
// channel tile (C % KPerBlock == 0). A descriptor whose valid range along the contiguous dimension
// ends in the middle of a tile would read past the end of the data.
//
// As for the other transfers, every lane holds a tensor coordinate (here of one row per slot: lane
// l of a wave owns the row slot * wave_size + l), moved with the tensor descriptor by
// MoveSrcSliceWindow. PrecomputeIdx turns the coordinates into the row indices: the element offset
// of the row, or the out of bounds index if the coordinate is not valid
// (coordinate_has_valid_offset_assuming_visible_index_is_valid). It is called for the next K step
// so that Load can issue the instructions as soon as possible.
template <typename ThreadGroup,
          typename BlockSliceLengths,
          typename ThreadClusterArrangeOrder,
          typename SrcData,
          typename DstData,
          typename SrcDesc,
          typename DstDesc,
          index_t PadInterval,
          index_t PadAmount>
struct ThreadGroupTensorSliceTransfer_TDM_Gather
{
    static_assert(remove_cvref_t<SrcDesc>::GetNumOfDimension() == 2 &&
                      remove_cvref_t<DstDesc>::GetNumOfDimension() == 2,
                  "Im2col TDM transfer works on 2D [M, K] descriptors.");
    static_assert(
        BlockSliceLengths::Size() == 2,
        "Block slice lengths must be [rows, contiguous elements of a row] (or the transposed).");
    static_assert(ck::is_same_v<SrcData, DstData>,
                  "TDM transfer does not support datatypes conversion.");

    using Index = MultiIndex<2>;

    static __device__ constexpr bool UseTdmInst() { return true; }

    static constexpr auto I0 = Number<0>{};
    static constexpr auto I1 = Number<1>{};

    using SrcCoord     = decltype(make_tensor_coordinate(SrcDesc{}, Index{}));
    using SrcCoordStep = decltype(make_tensor_coordinate_step(SrcDesc{}, Index{}));

    // As for ThreadGroupTensorSliceTransfer_TDM, ThreadClusterArrangeOrder maps new to old
    // dimensions and its first dimension is the slowest one: here the dimension of the gathered
    // rows (split between the waves), the second one being the contiguous elements of a row.
    // Sequence<0, 1> for a [rows, elements] descriptor (matrix A of a forward convolution),
    // Sequence<1, 0> for an [elements, rows] one (matrix B of a backward weight convolution:
    // [GemmN, GemmK], the rows being the GemmK pixels and a row the contiguous channels).
    // BlockSliceLengths are in the order of the descriptor. MPerBlock is the number of rows of the
    // block and KPerBlock the number of contiguous elements of a row in both cases.
    static_assert(ThreadClusterArrangeOrder::Size() == 2 &&
                      is_valid_sequence_map<ThreadClusterArrangeOrder>::value,
                  "Thread cluster arrange order must be a permutation of the two dimensions.");
    static constexpr index_t RowDim    = ThreadClusterArrangeOrder::At(I0);
    static constexpr index_t ColDim    = ThreadClusterArrangeOrder::At(I1);
    static constexpr index_t MPerBlock = BlockSliceLengths::At(Number<RowDim>{});
    static constexpr index_t KPerBlock = BlockSliceLengths::At(Number<ColDim>{});
    static constexpr index_t wave_num  = ThreadGroup::GetNumWaves();
    static constexpr index_t WaveSize  = ThreadGroup::GetNumOfThread() / wave_num;
    // 32-bit row indices (the element offset), 8 rows per instruction and one row per lane.
    static constexpr index_t RowsPerInst = 8;
    static_assert(MPerBlock % wave_num == 0, "MPerBlock must be divisible by the number of waves.");
    static constexpr index_t MPerWave = MPerBlock / wave_num;
    static_assert(MPerWave % RowsPerInst == 0,
                  "Rows per wave must be a multiple of the gather width (8 or 16).");
    static constexpr index_t NumInst     = MPerWave / RowsPerInst;
    static constexpr index_t RowsPerSlot = WaveSize;
    static constexpr index_t NumSlot     = (MPerWave + RowsPerSlot - 1) / RowsPerSlot;
    // Where the row indices wait between PrecomputeIdx and Load. With few gathers per wave the
    // words are moved to SGPRs by PrecomputeIdx (v_readlane off the critical path of Load). With
    // many gathers per wave they do not fit in the SGPRs next to the rest of the pipeline state:
    // the compiler would spill them to VGPR lanes (v_writelane / v_readlane around every
    // tensor_load), so they stay in VGPRs and the v_readlane is done by Load for the gather being
    // issued.
    // 8 dwords of indices per instruction
    static constexpr bool KeepIdxInSgpr = NumInst * 8 <= 16;

    __device__ constexpr ThreadGroupTensorSliceTransfer_TDM_Gather(
        const SrcDesc& src_desc,
        const Index& src_block_slice_origin,
        const DstDesc&,
        const Index& dst_block_slice_origin)
    {
        const index_t wave_id = amd_wave_read_first_lane(ThreadGroup::GetWaveId());
        const index_t lane    = static_cast<index_t>(__lane_id());
        dst_row_origin_       = dst_block_slice_origin[Number<RowDim>{}] + wave_id * MPerWave;

        static_for<0, NumSlot, 1>{}([&](auto slot) {
            src_coord_[slot] =
                make_tensor_coordinate(src_desc,
                                       MakeIndex(src_block_slice_origin[Number<RowDim>{}] +
                                                     wave_id * MPerWave + slot * RowsPerSlot + lane,
                                                 src_block_slice_origin[Number<ColDim>{}]));
        });
    }

    // multi index from the position of the row and the position inside the row
    static __device__ constexpr Index MakeIndex(index_t row, index_t col)
    {
        if constexpr(RowDim == 1)
        {
            return make_multi_index(col, row);
        }
        else
        {
            return make_multi_index(row, col);
        }
    }

    // PrecomputeIdx: row indices (element offset, or out of bounds for the invalid rows) of the
    // current K tile
    __device__ void PrecomputeIdx(const SrcDesc& src_desc)
    {
        static_for<0, NumSlot, 1>{}([&](auto slot) {
            const bool valid = coordinate_has_valid_offset_assuming_visible_index_is_valid(
                src_desc, src_coord_[slot]);
            // out of bounds row index for the invalid rows: zero filled by the instruction
            idx_[slot] = valid ? static_cast<uint32_t>(src_coord_[slot].GetOffset()) : 0xFFFFFFFFu;
        });

        if constexpr(KeepIdxInSgpr)
        {
            static_for<0, NumInst, 1>{}([&](auto q) {
                constexpr index_t slot  = (q * RowsPerInst) / RowsPerSlot;
                constexpr index_t lane0 = (q * RowsPerInst) % RowsPerSlot;
                static_for<0, 8, 1>{}([&](auto t) {
                    row_idx_[q][t] = __builtin_amdgcn_readlane(idx_[slot], lane0 + t);
                });
            });
        }
    }

    template <typename SrcBuffer, typename DstBuffer>
    __device__ void Load(const SrcBuffer& src_buf, const DstDesc& dst_desc, DstBuffer& dst_buf)
    {
        detail::CheckTdmBuffers<SrcBuffer, DstBuffer, SrcData, DstData>();

        const TDMConfig tdm_config = detail::MakeTdmPadConfig<PadInterval, PadAmount>();

        static_for<0, NumInst, 1>{}([&](auto q) {
            const index_t dst_offset =
                dst_desc.CalculateOffset(MakeIndex(dst_row_origin_ + q * RowsPerInst, 0));
            // the row pitch is one element, a row index is the element offset of the row. Indices
            // >= tensor_dim1 are out of bounds; valid ones are < 2^31 (the descriptors are smaller
            // than 2GB), invalid ones are 0xFFFFFFFF.
            const auto gather = [&](const uint32_t(&row_idx)[8]) {
                src_buf.TdmGatherCopyToLds(dst_buf,
                                           0,
                                           dst_offset,
                                           static_cast<uint32_t>(KPerBlock),
                                           0x7FFFFFFFu,
                                           1,
                                           static_cast<uint16_t>(KPerBlock),
                                           row_idx,
                                           tdm_config);
            };

            if constexpr(KeepIdxInSgpr)
            {
                gather(row_idx_[q]);
            }
            else
            {
                // the row indices of this gather go from the VGPR (lane l of slot s holds row s *
                // WaveSize + l) to the SGPRs of the descriptor only now, so only the 8 words of the
                // gather being issued are live
                constexpr index_t slot  = (q * RowsPerInst) / RowsPerSlot;
                constexpr index_t lane0 = (q * RowsPerInst) % RowsPerSlot;
                uint32_t row_idx[8];
                static_for<0, 8, 1>{}(
                    [&](auto t) { row_idx[t] = __builtin_amdgcn_readlane(idx_[slot], lane0 + t); });
                gather(row_idx);
            }
        });
    }

    __device__ void MoveSrcSliceWindow(const SrcDesc& src_desc, const Index& step)
    {
        const auto src_coord_step = make_tensor_coordinate_step(src_desc, step);
        static_for<0, NumSlot, 1>{}(
            [&](auto i) { move_tensor_coordinate(src_desc, src_coord_[i], src_coord_step); });
    }

    private:
    index_t dst_row_origin_;

    // per lane coordinate of the row (slot * WaveSize + lane), at the current K tile
    SrcCoord src_coord_[NumSlot];

    // row indices of the current K tile:
    // per lane element offset (or 0xFFFFFFFF) of the row (slot * WaveSize + lane), kept in VGPRs
    uint32_t idx_[NumSlot];

    // the same indices in SGPRs, see KeepIdxInSgpr
    uint32_t row_idx_[KeepIdxInSgpr ? NumInst : 1][8];
};

} // namespace detail

// TDM transfer of a block slice from global memory to LDS. The mode is selected at compile time
// from the source descriptor: plain mode (a box load, the descriptor is strided without padding)
// or, if the descriptor does not allow it, gather mode. Both have the same interface and template
// parameters.
template <typename ThreadGroup,
          typename BlockSliceLengths,
          typename ThreadClusterArrangeOrder,
          typename SrcData,
          typename DstData,
          typename SrcDesc,
          typename DstDesc,
          index_t PadInterval,
          index_t PadAmount>
using ThreadGroupTensorSliceTransfer_TDM =
    std::conditional_t<is_plain_tdm_descriptor_v<SrcDesc>,
                       detail::ThreadGroupTensorSliceTransfer_TDM_Plain<ThreadGroup,
                                                                        BlockSliceLengths,
                                                                        ThreadClusterArrangeOrder,
                                                                        SrcData,
                                                                        DstData,
                                                                        SrcDesc,
                                                                        DstDesc,
                                                                        PadInterval,
                                                                        PadAmount>,
                       detail::ThreadGroupTensorSliceTransfer_TDM_Gather<ThreadGroup,
                                                                         BlockSliceLengths,
                                                                         ThreadClusterArrangeOrder,
                                                                         SrcData,
                                                                         DstData,
                                                                         SrcDesc,
                                                                         DstDesc,
                                                                         PadInterval,
                                                                         PadAmount>>;

} // namespace ck
