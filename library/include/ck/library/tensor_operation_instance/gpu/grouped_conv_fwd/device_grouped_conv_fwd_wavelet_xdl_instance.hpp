// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "ck/ck.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_multiple_abd_xdl_waveletmodel_cshuffle_v3.hpp"
#include "ck/tensor_operation/gpu/element/element_wise_operation.hpp"

#include "ck/library/tensor_operation_instance/add_device_operation_instance.hpp"

namespace ck {
namespace tensor_operation {
namespace device {
namespace instance {

using namespace ck::tensor_layout::convolution;

using F16  = ck::half_t;
using BF16 = ck::bhalf_t;
using F32  = float;
template <ck::index_t... Is>
using S = ck::Sequence<Is...>;

using Empty_Tuple = ck::Tuple<>;

using PassThrough = ck::tensor_operation::element_wise::PassThrough;

static constexpr auto ConvFwdDefault =
    ck::tensor_operation::device::ConvolutionForwardSpecialization::Default;
static constexpr auto ConvFwdOddC =
    ck::tensor_operation::device::ConvolutionForwardSpecialization::OddC;
template <ck::index_t NDimSpatial,
          typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename ELayout,
          typename DataType,
          ck::tensor_operation::device::ConvolutionForwardSpecialization ConvSpec>
using device_grouped_conv_fwd_wavelet_xdl_c_shuffle_instances = std::tuple<
    // clang-format off
        //#########################################################|      NumDim|       A|       B|          Ds|       E| AData| BData| AccData| CShuffle|          Ds| EData|           A|           B|         CDE|    ConvForward|  TileLoad|  TileMath|  MPer|  NPer|  KPer| K1| MPer| NPer| MXdl| NXdl|  ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockLds|  BBlockTransfer| BBlockTransfer| BBlockTransfer| BlockTransfer| BBlockTransfer| BBlockTransfer| BBlockLds|    CShuffle|    CShuffle| CBlockTransferClusterLengths|  CBlockTransfer|
        //#########################################################|     Spatial|  Layout|  Layout|      Layout|  Layout|  Type|  Type|    Type| DataType|    DataType|  Type| Elementwise| Elementwise| Elementwise| Specialization|    Thread|    Thread| Block| Block| Block|   |  XDL|  XDL|  Per|  Per|   ThreadCluster|  ThreadCluster| SrcAccessOrder|   SrcVectorDim|      SrcScalar|      DstScalar| AddExtraM|   ThreadCluster|  ThreadCluster| SrcAccessOrder|  SrcVectorDim|      SrcScalar|      DstScalar| AddExtraN| MXdlPerWave| NXdlPerWave|         _MBlock_MWaveMPerXdl| ScalarPerVector|
        //#########################################################|            |        |        |            |        |      |      |        |         |            |      |   Operation|   Operation|   Operation|               | GroupSize| GroupSize|      |      |      |   |     |     | Wave| Wave| Lengths_K0_M_K1|   ArrangeOrder|               |               |      PerVector|   PerVector_K1|          | Lengths_K0_N_K1|   ArrangeOrder|               |              |      PerVector|   PerVector_K1|          |  PerShuffle|  PerShuffle|         _NBlock_NWaveNPerXdl|   _NWaveNPerXdl|
        //#########################################################|            |        |        |            |        |      |      |        |         |            |      |            |            |            |               |          |          |      |      |      |   |     |     |     |     |                |               |               |               |               |               |          |                |               |               |              |               |               |          |            |            |                             |                |
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       128,       256,   128,    64,    64,  8,   32,   32,    2,    1,     S<8, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<8, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               8>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       128,       256,   128,    64,    64,  8,   32,   32,    1,    2,     S<8, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<8, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               4>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   128,    64,    64,  8,   32,   32,    1,    2,     S<8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               4>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,    64,   128,    64,  8,   32,   32,    2,    1,     S<8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,              S<1, 16, 1, 16>,               8>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       128,       256,   256,    64,    64,  8,   32,   32,    2,    2,     S<8, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<8, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               4>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,    64,    64,  8,   32,   32,    2,    2,     S<8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               4>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       128,       256,   128,    64,   128,  8,   32,   32,    1,    2,     S<16, 8, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<16, 8, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               4>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       128,       256,    64,    64,   128,  8,   32,   32,    1,    1,     S<16, 8, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<16, 8, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               8>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,    64,    64,   128,  8,   32,   32,    1,    1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,               S<1, 32, 1, 8>,               8>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       128,       256,    64,   128,   128,  8,   32,   32,    2,    1,     S<16, 8, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,     S<16, 8, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,              S<1, 16, 1, 16>,               8>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,    64,   128,   128,  8,   32,   32,    2,    1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,              S<1, 16, 1, 16>,               8>
    // clang-format on
    >;

template <ck::index_t NDimSpatial,
          typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename ELayout,
          typename DataType,
          ck::tensor_operation::device::ConvolutionForwardSpecialization ConvSpec>
using device_grouped_conv_fwd_wavelet_direct_load_xdl_c_shuffle_instances = std::tuple<
    // clang-format off
        //#########################################################|      NumDim|       A|       B|          Ds|       E|      AData|      BData| AccData|      CShuffle|          Ds|      EData|           A|           B|         CDE|    ConvForward|  TileLoad|  TileMath|  MPer|  NPer|  KPer| K1| MPer| NPer| MXdl| NXdl|  ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockLds|  BBlockTransfer| BBlockTransfer| BBlockTransfer| BlockTransfer| BBlockTransfer| BBlockTransfer| BBlockLds|    CShuffle|    CShuffle| CBlockTransferClusterLengths|  CBlockTransfer| ACompute| BCompute| Num      | Direct | UseTdm | Named   |
        //#########################################################|     Spatial|  Layout|  Layout|      Layout|  Layout|       Type|       Type|    Type|      DataType|    DataType|       Type| Elementwise| Elementwise| Elementwise| Specialization|    Thread|    Thread| Block| Block| Block|   |  XDL|  XDL|  Per|  Per|   ThreadCluster|  ThreadCluster| SrcAccessOrder|   SrcVectorDim|      SrcScalar|      DstScalar| AddExtraM|   ThreadCluster|  ThreadCluster| SrcAccessOrder|  SrcVectorDim|      SrcScalar|      DstScalar| AddExtraN| MXdlPerWave| NXdlPerWave|         _MBlock_MWaveMPerXdl| ScalarPerVector| Type    | Type    | GroupsTo | Load   |        | Barrier |
        //#########################################################|            |        |        |            |        |           |           |        |              |            |           |   Operation|   Operation|   Operation|               | GroupSize| GroupSize|      |      |      |   |     |     | Wave| Wave| Lengths_K0_M_K1|   ArrangeOrder|               |               |      PerVector|   PerVector_K1|          | Lengths_K0_N_K1|   ArrangeOrder|               |              |      PerVector|   PerVector_K1|          |  PerShuffle|  PerShuffle|         _NBlock_NWaveNPerXdl|   _NWaveNPerXdl|         |         | Merge    |        |        |         |
        //#########################################################|            |        |        |            |        |           |           |        |              |            |           |            |            |            |               |          |          |      |      |      |   |     |     |     |     |                |               |               |               |               |               |          |                |               |               |              |               |               |          |            |            |                             |                |         |         |          |        |        |         |
        // --- KPerBlock = 128
        // NPerBlock = 256
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   256,   128,  8,   16,   16,    2,   16,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           8,              S<1, 32, 1, 16>,               8, DataType, DataType,         1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   256,   128,  8,   16,   16,    2,   16,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           8,              S<1, 32, 1, 16>,               8, DataType, DataType,         1, true,   true>,
        // NPerBlock = 192
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   192,   128,  8,   16,   16,    4,    6,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,              S<1, 64, 1,  8>,               8, DataType, DataType,         1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   192,   128,  8,   16,   16,    4,    6,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           1,              S<1, 64, 1,  8>,               8, DataType, DataType,         1, true,   true>,
        // NPerBlock = 160
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   160,   128,  8,   16,   16,    2,   10,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           2,           1,              S<1,256, 1,  2>,               8, DataType, DataType,         1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,   160,   128,  8,   16,   16,    4,   10,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           2,           1,              S<1,128, 1,  2>,               8, DataType, DataType,         1, true,   true,    true>,
        // NPerBlock = 128
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,   128,   128,  8,   16,   16,    8,    4,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           2,              S<1, 16, 1, 16>,               8, DataType, DataType,         1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,   128,   128,  8,   16,   16,    4,    8,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           4,              S<1, 16, 1, 16>,               8, DataType, DataType,         1, true,   true,    true>,
        // NPerBlock = 64
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   512,    64,   128,  8,   16,   16,    4,    4,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           2,              S<1, 64, 1,  8>,               8, DataType, DataType,         1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   512,    64,   128,  8,   16,   16,    8,    4,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           2,              S<1, 32, 1,  8>,               8, DataType, DataType,         1, true>,

        // --- KPerBlock = 64
        // NPerBlock = 128
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   128,    64,  8,   16,   16,    2,    8,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           4,              S<1, 64, 1,  8>,               8, DataType, DataType,         1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,   128,    64,  8,   16,   16,    4,    8,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           4,              S<1, 32, 1,  8>,               8, DataType, DataType,         1, true,   true,    true>,
        // NPerBlock = 64
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   512,    64,    64,  8,   16,   16,    8,    4,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           2,              S<1, 64, 1,  4>,               8, DataType, DataType,         1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   512,    64,    64,  8,   16,   16,    4,    4,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           2,              S<1,128, 1,  4>,               8, DataType, DataType,         1, true>,

        // --- KPerBlock = 32
        // NPerBlock = 256
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   256,    32,  8,   16,   16,    2,   16,    S< 4, 64, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S< 4, 64, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           1,           8,              S<1, 32, 1, 16>,               8, DataType, DataType, 1, true>,
        // NPerBlock = 128
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   128,    32,  8,   16,   16,    8,    2,    S< 4, 64, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S< 4, 64, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           2,           1,              S<1, 64, 1,  8>,               8, DataType, DataType, 1, true>,
        // NPerBlock = 64
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   DataType,   DataType,     F32,      DataType, Empty_Tuple,   DataType, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   512,    64,    32,  8,   16,   16,    8,    2,    S< 4, 64, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              8,              8,         1,    S< 4, 64, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              8,              8,         1,           2,           1,              S<1,128, 1,  4>,               8, DataType, DataType, 1, true>
    // clang-format on
    >;

template <ck::index_t NDimSpatial,
          typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename ELayout,
          ck::tensor_operation::device::ConvolutionForwardSpecialization ConvSpec>
using device_grouped_conv_fwd_wavelet_xdl_c_shuffle_f32_instances = std::tuple<
    // clang-format off
        //#########################################################|      NumDim|       A|       B|          Ds|       E| AData| BData| AccData| CShuffle|          Ds| EData|           A|           B|         CDE|    ConvForward|  TileLoad|  TileMath|  MPer|  NPer|  KPer| K1| MPer| NPer| MXdl| NXdl|  ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockTransfer| ABlockLds|  BBlockTransfer| BBlockTransfer| BBlockTransfer| BlockTransfer| BBlockTransfer| BBlockTransfer| BBlockLds|    CShuffle|    CShuffle| CBlockTransferClusterLengths|  CBlockTransfer|
        //#########################################################|     Spatial|  Layout|  Layout|      Layout|  Layout|  Type|  Type|    Type| DataType|    DataType|  Type| Elementwise| Elementwise| Elementwise| Specialization|    Thread|    Thread| Block| Block| Block|   |  XDL|  XDL|  Per|  Per|   ThreadCluster|  ThreadCluster| SrcAccessOrder|   SrcVectorDim|      SrcScalar|      DstScalar| AddExtraM|   ThreadCluster|  ThreadCluster| SrcAccessOrder|  SrcVectorDim|      SrcScalar|      DstScalar| AddExtraN| MXdlPerWave| NXdlPerWave|         _MBlock_MWaveMPerXdl| ScalarPerVector|
        //#########################################################|            |        |        |            |        |      |      |        |         |            |      |   Operation|   Operation|   Operation|               | GroupSize| GroupSize|      |      |      |   |     |     | Wave| Wave| Lengths_K0_M_K1|   ArrangeOrder|               |               |      PerVector|   PerVector_K1|          | Lengths_K0_N_K1|   ArrangeOrder|               |              |      PerVector|   PerVector_K1|          |  PerShuffle|  PerShuffle|         _NBlock_NWaveNPerXdl|   _NWaveNPerXdl|
        //#########################################################|            |        |        |            |        |      |      |        |         |            |      |            |            |            |               |          |          |      |      |      |   |     |     |     |     |                |               |               |               |               |               |          |                |               |               |              |               |               |          |            |            |                             |                |
        // Wavelet DirectLoad pipeline
        // --- KPerBlock = 64
        // NPerBlock = 256
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   256,    64,  4,   16,   16,    2,   16,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           8,              S<1, 32, 1, 16>,               4, F32, F32, 1, true>,

        // NPerBlock = 128
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,   128,    64,  4,   16,   16,   16,    2,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           1,              S<1, 16, 1, 16>,               4, F32, F32, 1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   128,    64,  4,   16,   16,    8,    2,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           1,              S<1, 32, 1, 16>,               4, F32, F32, 1, true>,

        // NPerBlock = 64
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,    64,    64,  4,   16,   16,    2,    4,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           2,              S<1, 64, 1,  8>,               4, F32, F32, 1, true>,
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,    64,    64,  4,   16,   16,    8,    2,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S<16, 16, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           1,              S<1, 32, 1,  8>,               4, F32, F32, 1, true>,

        // --- KPerBlock = 32
        // NPerBlock = 256
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   256,    32,  4,   16,   16,    4,    8,    S<  8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           2,              S<1, 32, 1, 16>,               4, F32, F32, 1, true>,

        // NPerBlock = 128
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       512,   256,   128,    32,  4,   16,   16,    8,    2,    S<  8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           1,              S<1, 32, 1, 16>,               4, F32, F32, 1, true>,

        // NPerBlock = 64
        DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, Empty_Tuple, ELayout,   F32,   F32,     F32,      F32, Empty_Tuple,   F32, PassThrough, PassThrough, PassThrough,       ConvSpec,       256,       256,   256,    64,    32,  4,   16,   16,    8,    2,    S<  8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,              2,              4,              4,         1,    S< 8, 32, 1>,     S<1, 0, 2>,     S<1, 0, 2>,             2,              4,              4,         1,           1,           1,              S<1, 32, 1,  8>,               4, F32, F32, 1, true>

    // clang-format on
    >;

template <index_t NDimSpatial,
          typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename ELayout,
          typename DataType,
          ConvolutionForwardSpecialization ConvSpec>
using device_grouped_conv_fwd_wavelet_xdl_c_shuffle_instances_part1 = std::tuple<
    // clang-format off
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 256, 64, 64, 8, 16, 16, 4, 4, S<8, 32, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<8, 32, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 1, 2, S<1, 64, 1, 4>, 8, DataType, DataType, 1, true, true, false>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 64, 64, 128, 8, 16, 16, 2, 2, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 2, 1, S<1, 64, 1, 4>, 8, DataType, DataType, 1, true, true, false>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 64, 128, 128, 8, 16, 16, 2, 4, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 1, 2, S<1, 32, 1, 8>, 8, DataType, DataType, 1, true, true, true>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 128, 128, 128, 8, 16, 16, 4, 4, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 1, 2, S<1, 32, 1, 8>, 8, DataType, DataType, 1, true, true, false>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 128, 64, 128, 8, 16, 16, 2, 4, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 1, 2, S<1, 64, 1, 4>, 8, DataType, DataType, 1, true, true, false>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 128, 128, 128, 8, 16, 16, 4, 4, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 1, 2, S<1, 32, 1, 8>, 8, DataType, DataType, 1, true, true, true>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 128, 512, 256, 256, 128, 8, 16, 16, 2, 16, S<16, 8, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<16, 8, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 1, 2, S<1, 128, 1, 4>, 8, DataType, DataType, 1, true, true, true>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 128, 512, 256, 64, 64, 8, 16, 16, 2, 4, S<8, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<8, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 1, 2, S<1, 128, 1, 4>, 8, DataType, DataType, 1, true, true, false>
    // clang-format on
    >;

template <index_t NDimSpatial,
          typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename ELayout,
          typename DataType,
          ConvolutionForwardSpecialization ConvSpec>
using device_grouped_conv_fwd_wavelet_xdl_c_shuffle_instances_part2 = std::tuple<
    // clang-format off
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 64, 64, 64, 4, 16, 16, 2, 2, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 4, 4, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 4, 4, 1, 1, 1, S<1, 32, 1, 8>, 4, DataType, DataType, 1, true, true, false>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 64, 128, 64, 4, 16, 16, 2, 4, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 4, 4, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 4, 4, 1, 1, 1, S<1, 32, 1, 8>, 4, DataType, DataType, 1, true, true, false>,
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 64, 64, 128, 4, 16, 16, 2, 2, S<32, 8, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 4, 4, 1, S<32, 8, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 4, 4, 1, 1, 1, S<1, 16, 1, 16>, 2, DataType, DataType, 1, true, true, false>
    // clang-format on
    >;

template <index_t NDimSpatial,
          typename ALayout,
          typename BLayout,
          typename DsLayout,
          typename ELayout,
          typename DataType,
          ConvolutionForwardSpecialization ConvSpec>
using device_grouped_conv_fwd_wavelet_xdl_c_shuffle_instances_part3 = std::tuple<
    // clang-format off
    DeviceGroupedConvFwdMultipleABD_WaveletModel_Xdl_CShuffle_V3<NDimSpatial, ALayout, BLayout, DsLayout, ELayout, DataType, DataType, F32, DataType, Empty_Tuple, DataType, PassThrough, PassThrough, PassThrough, ConvSpec, 256, 256, 256, 32, 128, 8, 16, 16, 4, 2, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, S<16, 16, 1>, S<1, 0, 2>, S<1, 0, 2>, 2, 8, 8, 1, 2, 1, S<1, 128, 1, 2>, 8, DataType, DataType, 1, true, true, false>
    // clang-format on
    >;

} // namespace instance
} // namespace device
} // namespace tensor_operation
} // namespace ck
