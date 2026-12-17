// SPDX-License-Identifier: MIT
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "ck/library/utility/device_memory.hpp"
#include "ck/utility/data_type.hpp"
#include "ck/host_utility/device_prop.hpp"
#include "ck/host_utility/hip_check_error.hpp"
#include "ck/utility/dtype_vector.hpp"
#include "ck/utility/type_convert.hpp"
#include "ck/utility/env.hpp"
#include "ck/utility/common_header.hpp"

using ::ck::DeviceMem;
using F8DataType = ck::f8_t;

// Very specific M and K values for illustrative purposes
constexpr int K = 16; // rows must be 128 bit aligned
constexpr int M = 32;

/**
 * \brief async load 32x16 matrix from \a in into LDS, store LDS data into \a out.
 */
__global__ void async_load_store_kernel(F8DataType* in, F8DataType* out, const int stride)
{
    // basic consistency check
    if(K > stride)
        return;

    __shared__ F8DataType shared_mem[M * K];

    int tid          = threadIdx.x;
    int global_index = tid * stride;
    int lds_index    = tid * K;

    __attribute__((address_space(3))) F8DataType* lds_ptr =
        reinterpret_cast<__attribute__((address_space(3))) F8DataType*>(
            reinterpret_cast<uintptr_t>(shared_mem + lds_index));
    __attribute__((address_space(1))) F8DataType* g_ptr_in =
        reinterpret_cast<__attribute__((address_space(1))) F8DataType*>(
            reinterpret_cast<uintptr_t>(in + global_index));
    __attribute__((address_space(1))) F8DataType* g_ptr_out =
        reinterpret_cast<__attribute__((address_space(1))) F8DataType*>(
            reinterpret_cast<uintptr_t>(out + global_index));

    ck::amd_async_copy_to_lds_impl<F8DataType, K, 0, false>(g_ptr_in, 0, lds_ptr);

    ck::block_sync_lds_async_load();

    ck::amd_async_store_to_global_impl<F8DataType, K>(lds_ptr, g_ptr_out);

    ck::block_sync_lds_async_load();
}

TEST(SYNCHRONIZATION, AsyncLDSLoadStore)
{
    hipDeviceProp_t devProp;
    HIP_CHECK_ERROR(hipGetDeviceProperties(&devProp, 0));

    const uint32_t mat_size = M * K; // M=32, K=16

    DeviceMem in(mat_size * sizeof(F8DataType));
    std::vector<F8DataType> in_host(mat_size);
    // Initialize the input data
    for(uint32_t i = 0; i < M; ++i)
    {
        for(uint32_t j = 0; j < K; ++j)
        {
            in_host[i * K + j] =
                ck::type_convert<F8DataType>(static_cast<float>(i * K + j) / 10.0f);
        }
    }
    in.ToDevice(in_host.data());

    DeviceMem out(mat_size * sizeof(F8DataType));
    out.SetZero();

    const uint32_t THREADS_PER_BLOCK_X = 32;
    const uint32_t THREADS_PER_BLOCK_Y = 1;
    const uint32_t THREADS_PER_BLOCK_Z = 1;
    const uint32_t GRID_X              = 1;
    const uint32_t GRID_Y              = 1;
    dim3 dimGrid(GRID_X, GRID_Y);
    dim3 dimBlock(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y, THREADS_PER_BLOCK_Z);
    // Launching kernel from host
    async_load_store_kernel<<<dimGrid, dimBlock>>>(static_cast<F8DataType*>(in.GetDeviceBuffer()),
                                                   static_cast<F8DataType*>(out.GetDeviceBuffer()),
                                                   K);
    HIP_CHECK_ERROR(hipGetLastError());

    // Memory transfer from device to host
    std::vector<F8DataType> out_host(mat_size);
    out.FromDevice(out_host.data());

    for(ck::index_t i = 0; i < M; ++i)
    {
        for(ck::index_t j = 0; j < K; ++j)
        {
            EXPECT_EQ(in_host[i * K + j], out_host[i * K + j]);
        }
    }
}

namespace {

// Async global->LDS loads of a 16 KiB tile per workgroup, then ordinary LDS reads of the whole
// tile. LDS holds a sentinel before the loads, so a read that is not ordered after the load of its
// element returns the sentinel. Most elements are read by a lane of another wave than the one that
// loaded them.
constexpr int BlockSize      = 256; // 8 waves of 32 lanes
constexpr int LoadsPerThread = 4;
constexpr int ElemsPerLoad   = 4; // 16 bytes of int32_t per load
constexpr int TileElems      = BlockSize * LoadsPerThread * ElemsPerLoad;
constexpr int NumBlocks      = 128;
constexpr int32_t Sentinel   = -1;

// The DynamicBuffer::AsyncCopyToLds implementations with a per-lane validity.
enum class AsyncCopy
{
    Default,     // UseFullAssembly = false
    FullAssembly // UseFullAssembly = true
};

// The syncs that complete the async loads and publish LDS to the workgroup.
enum class AsyncLoadSync
{
    BlockSyncLdsAsyncLoad,
    BlockSyncLdsDirectLoad
};

template <AsyncCopy Copy, AsyncLoadSync Sync>
__global__ void async_copy_then_read_kernel(const int32_t* in, int32_t* out)
{
    __shared__ int32_t lds[TileElems];

    const int tid          = static_cast<int>(threadIdx.x);
    const ck::index_t base = static_cast<ck::index_t>(blockIdx.x) * TileElems;

    for(int i = tid; i < TileElems; i += BlockSize)
    {
        lds[i] = Sentinel;
    }
    ck::block_sync_lds();

    const auto src_buf =
        ck::make_dynamic_buffer<ck::AddressSpaceEnum::Global>(in + base, TileElems);
    auto dst_buf = ck::make_dynamic_buffer<ck::AddressSpaceEnum::Lds>(lds, TileElems);
    for(int load = 0; load < LoadsPerThread; ++load)
    {
        const ck::index_t offset = (load * BlockSize + tid) * ElemsPerLoad;
        src_buf.template AsyncCopyToLds<decltype(dst_buf),
                                        ElemsPerLoad,
                                        0,
                                        Copy == AsyncCopy::FullAssembly>(
            dst_buf, offset, offset, true);
    }

    if constexpr(Sync == AsyncLoadSync::BlockSyncLdsAsyncLoad)
    {
        ck::block_sync_lds_async_load();
    }
    else
    {
        ck::block_sync_lds_direct_load();
    }

    for(int i = tid; i < TileElems; i += BlockSize)
    {
        out[base + i] = lds[i];
    }
}

template <AsyncCopy Copy, AsyncLoadSync Sync>
void TestAsyncCopyThenRead()
{
    if(ck::get_device_name().rfind("gfx125", 0) != 0)
    {
        GTEST_SKIP() << "the async global->LDS loads need a gfx125 device";
    }

    const std::size_t num_elems = static_cast<std::size_t>(NumBlocks) * TileElems;
    std::vector<int32_t> in_host(num_elems);
    std::iota(in_host.begin(), in_host.end(), 0); // distinct values, none equal to Sentinel
    DeviceMem in(num_elems * sizeof(int32_t));
    in.ToDevice(in_host.data());

    std::vector<int32_t> out_host(num_elems, Sentinel);
    DeviceMem out(num_elems * sizeof(int32_t));
    out.ToDevice(out_host.data());

    async_copy_then_read_kernel<Copy, Sync>
        <<<NumBlocks, BlockSize>>>(static_cast<const int32_t*>(in.GetDeviceBuffer()),
                                   static_cast<int32_t*>(out.GetDeviceBuffer()));
    HIP_CHECK_ERROR(hipGetLastError());
    out.FromDevice(out_host.data());

    std::size_t num_wrong = 0;
    for(std::size_t i = 0; i < num_elems; ++i)
    {
        num_wrong += out_host[i] != in_host[i] ? 1 : 0;
    }
    const auto first_wrong =
        std::mismatch(out_host.begin(), out_host.end(), in_host.begin()).first - out_host.begin();
    EXPECT_EQ(num_wrong, std::size_t{0})
        << "of " << num_elems << " elements, the first wrong one is " << first_wrong;
}

} // namespace

TEST(SYNCHRONIZATION, AsyncCopyToLdsThenBlockSyncLdsAsyncLoad)
{
    TestAsyncCopyThenRead<AsyncCopy::Default, AsyncLoadSync::BlockSyncLdsAsyncLoad>();
}

TEST(SYNCHRONIZATION, AsyncCopyToLdsFullAssemblyThenBlockSyncLdsAsyncLoad)
{
    TestAsyncCopyThenRead<AsyncCopy::FullAssembly, AsyncLoadSync::BlockSyncLdsAsyncLoad>();
}

TEST(SYNCHRONIZATION, AsyncCopyToLdsThenBlockSyncLdsDirectLoad)
{
    TestAsyncCopyThenRead<AsyncCopy::Default, AsyncLoadSync::BlockSyncLdsDirectLoad>();
}

TEST(SYNCHRONIZATION, AsyncCopyToLdsFullAssemblyThenBlockSyncLdsDirectLoad)
{
    TestAsyncCopyThenRead<AsyncCopy::FullAssembly, AsyncLoadSync::BlockSyncLdsDirectLoad>();
}
