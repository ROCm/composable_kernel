// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <numeric>
#include <functional>
#include "ck_tile/core/config.hpp"
#include "ck_tile/core/utility/ignore.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/hip_check_error.hpp"
#include "ck_tile/host/stream_config.hpp"
#include "ck_tile/host/timer.hpp"
#include "ck_tile/host/flush_icache.hpp"
#include "ck_tile/host/rotating_buffers.hpp"
#include <cstddef>
#include <hip/hip_runtime.h>

#if __clang_major__ >= 23
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wlifetime-safety-intra-tu-suggestions"
#pragma clang diagnostic ignored "-Wlifetime-safety-lifetimebound-violation"
#endif
namespace ck_tile {

template <typename T, typename = void>
inline constexpr bool kattr_no_packed_fp32_ops_v = false;
template <typename T>
inline constexpr bool
    kattr_no_packed_fp32_ops_v<T, std::void_t<decltype(T::kattr_no_packed_fp32_ops)>> =
        T::kattr_no_packed_fp32_ops;

template <typename T, typename = void>
inline constexpr int kattr_max_waves_per_eu_v = 0;
template <typename T>
inline constexpr int kattr_max_waves_per_eu_v<T, std::void_t<decltype(T::kattr_max_waves_per_eu)>> =
    T::kattr_max_waves_per_eu;

// TODO: rename to something more specific (e.g. kernel_attr_no_packed_fp32) since
// kernel_attr<bool> only controls the no-packed-fp32-ops flag, not a general attribute bag.
template <bool no_packed_fp32_ops>
struct kernel_attr
{
    // The kernel function attribute "no-packed-fp32-ops": Disable the use of packed FP32
    // instructions so that they can be co-executed with matrix operations
    static constexpr bool kattr_no_packed_fp32_ops = no_packed_fp32_ops;
};

template <int max_waves_per_eu>
struct kernel_attr_max_waves_per_eu
{
    static constexpr int kattr_max_waves_per_eu = max_waves_per_eu;
};

// Compose an architecture tag with kernel attributes.
// Inherits ArchTag for symbol mangling and adds attribute flags.
// kernel_attr_for<gfx950_t>              -> gfx950_t  (identity)
// kernel_attr_for<gfx950_t, kernel_attr<true>> -> unique type with attribute
namespace detail {
template <typename ArchTag, typename... Attrs>
struct kernel_attr_for_impl : ArchTag, Attrs...
{
};

template <typename ArchTag, typename... Attrs>
struct kernel_attr_for_helper
{
    using type = kernel_attr_for_impl<ArchTag, Attrs...>;
};

template <typename ArchTag>
struct kernel_attr_for_helper<ArchTag>
{
    using type = ArchTag;
};
} // namespace detail

template <typename ArchTag, typename... Attrs>
using kernel_attr_for = typename detail::kernel_attr_for_helper<ArchTag, Attrs...>::type;

#if CK_TILE_USE_LAUNCH_BOUNDS
// Use compiler-specific encoding of MinBlockPerCu, where 0 is "unspecified".
#define KENTRY_MIN_WAVES_PER_EU (0 < (MinBlockPerCu) ? (MinBlockPerCu) : 0)
#define KENTRY_LAUNCH_BOUNDS __launch_bounds__(Kernel::kBlockSize, KENTRY_MIN_WAVES_PER_EU)
// amdgpu_waves_per_eu is ignored when __launch_bounds__ also gives a minimum
#define KENTRY_LAUNCH_BOUNDS_NO_MIN __launch_bounds__(Kernel::kBlockSize)
#else
#define KENTRY_LAUNCH_BOUNDS
#define KENTRY_LAUNCH_BOUNDS_NO_MIN
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define KENTRY_BODY Kernel{}(args...)
#define KENTRY_ATTR_NO_PACKED_FP32_OPS __attribute__((target("no-packed-fp32-ops")))
#define KENTRY_ATTR_MAX_WAVES_PER_EU \
    __attribute__((amdgpu_waves_per_eu(1, kattr_max_waves_per_eu_v<Attr>)))
#else
#define KENTRY_BODY (..., (ignore = args, 0))
#define KENTRY_ATTR_NO_PACKED_FP32_OPS
#define KENTRY_ATTR_MAX_WAVES_PER_EU
#endif

template <int MinBlockPerCu, typename Kernel, typename... Args>
KENTRY_LAUNCH_BOUNDS __global__ void kentry(Args... args)
{
    KENTRY_BODY;
}
template <typename Attr, int MinBlockPerCu, typename Kernel, typename... Args>
KENTRY_LAUNCH_BOUNDS __global__ //
    std::enable_if_t<!kattr_no_packed_fp32_ops_v<Attr>>
    kentry(Args... args)
{
    KENTRY_BODY;
}
template <typename Attr, int MinBlockPerCu, typename Kernel, typename... Args>
KENTRY_LAUNCH_BOUNDS KENTRY_ATTR_NO_PACKED_FP32_OPS __global__ //
    std::enable_if_t<kattr_no_packed_fp32_ops_v<Attr>>
    kentry(Args... args)
{
    KENTRY_BODY;
}
template <typename Attr, typename Kernel, typename... Args>
KENTRY_LAUNCH_BOUNDS_NO_MIN KENTRY_ATTR_MAX_WAVES_PER_EU __global__ void
kentry_max_waves(Args... args)
{
    KENTRY_BODY;
}

#undef KENTRY_LAUNCH_BOUNDS
#undef KENTRY_LAUNCH_BOUNDS_NO_MIN
#undef KENTRY_MIN_WAVES_PER_EU
#undef KENTRY_BODY
#undef KENTRY_ATTR_NO_PACKED_FP32_OPS
#undef KENTRY_ATTR_MAX_WAVES_PER_EU

//
// return a anonymous functor(lambda) to be called later
// the KernelImpl should be a class without non-static data member, or let's say
// can be instantiate with "KernelImpl{}"
//
// the "static __device__ operator()(some_arg)" is the entry point of KernelImpl
//
// Attr can be used to support linking multiple object files that have the same kernel compiled for
// different architectures. In this case each object file has to use a different tag (gfx9_t,
// gfx12_t etc.), so the kernel will have different symbols for each architecture. It can also be
// used to pass some compile-time attributes to the kernel.
template <int MinBlockPerCu = CK_TILE_MIN_BLOCK_PER_CU,
          typename Attr     = void,
          typename KernelImpl,
          typename... Args>
CK_TILE_HOST auto make_kernel(KernelImpl /*f*/,
                              dim3 grid_dim,
                              dim3 block_dim,
                              std::size_t lds_byte,
                              [[clang::lifetimebound]] Args... args)
{
    const auto kernel = []() {
        if constexpr(std::is_void_v<Attr>)
            return kentry<MinBlockPerCu, KernelImpl, Args...>;
        else if constexpr(kattr_max_waves_per_eu_v<Attr> > 0)
        {
            static_assert(!kattr_no_packed_fp32_ops_v<Attr>);
            static_assert(MinBlockPerCu <= 0, "kentry_max_waves ignores MinBlockPerCu");
            return kentry_max_waves<Attr, KernelImpl, Args...>;
        }
        else
            return kentry<Attr, MinBlockPerCu, KernelImpl, Args...>;
    }();
    return [=](const stream_config& s) {
        kernel<<<grid_dim, block_dim, lds_byte, s.stream_id_>>>(args...);
    };
}

//
// overload of make_kernel: Cluster launch version of make_kernel
//
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
template <int MinBlockPerCu = CK_TILE_MIN_BLOCK_PER_CU, typename KernelImpl, typename... Args>
CK_TILE_HOST auto make_kernel(KernelImpl /*f*/,
                              dim3 cluster_dim,
                              dim3 grid_dim,
                              dim3 block_dim,
                              std::size_t lds_byte,
                              Args... args)
{
    const auto kernel = kentry<MinBlockPerCu, KernelImpl, Args...>;
    return [=](const stream_config& s) {
        // Set cluster dimensions as launch attributes
        hipLaunchConfig_t config{};
        config.gridDim          = grid_dim;
        config.blockDim         = block_dim;
        config.dynamicSmemBytes = lds_byte;
        config.stream           = s.stream_id_;

        hipLaunchAttribute attrs[1];
        attrs[0].id               = hipLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = cluster_dim.x;
        attrs[0].val.clusterDim.y = cluster_dim.y;
        attrs[0].val.clusterDim.z = cluster_dim.z;
        config.attrs              = attrs;
        config.numAttrs           = 1;

        // Launch kernel with cluster attributes
        return hipLaunchKernelEx(&config, kernel, args...);
    };
}
#endif

// devices the per-device caches of make_cluster_kernel and get_max_cluster_size cover
inline constexpr int kMaxCachedDevices = 64;
// workgroups in a cluster at most (gfx1250)
inline constexpr int kMaxClusterWorkgroups = 16;

#if CK_TILE_ENABLE_CLUSTER_LAUNCH
// An empty kernel to ask the runtime about clusters with (see get_max_cluster_size).
template <typename = void>
__global__ void kentry_cluster_probe()
{
}

//
// Cluster launch with a run-time cluster size, for launches that must keep their clusters when
// the stream is captured into a HIP graph: capture drops a cluster size that hipLaunchKernelEx
// gets as a launch attribute (the make_kernel overload above), while the capture of
// hipDrvLaunchKernelEx keeps it. Attr selects the entry as in make_kernel.
//
template <int MinBlockPerCu = CK_TILE_MIN_BLOCK_PER_CU,
          typename Attr     = void,
          typename KernelImpl,
          typename... Args>
CK_TILE_HOST auto make_cluster_kernel(KernelImpl /*f*/,
                                      dim3 cluster_dim,
                                      dim3 grid_dim,
                                      dim3 block_dim,
                                      std::size_t lds_byte,
                                      Args... args)
{
    return [=](const stream_config& s) {
        // hipGetFuncBySymbol returns the handle for the current device: one per device
        static std::array<std::atomic<hipFunction_t>, kMaxCachedDevices> per_device{};
        const void* sym = []() {
            if constexpr(std::is_void_v<Attr>)
                return reinterpret_cast<const void*>(&kentry<MinBlockPerCu, KernelImpl, Args...>);
            else if constexpr(kattr_max_waves_per_eu_v<Attr> > 0)
            {
                static_assert(!kattr_no_packed_fp32_ops_v<Attr>);
                static_assert(MinBlockPerCu <= 0, "kentry_max_waves ignores MinBlockPerCu");
                return reinterpret_cast<const void*>(&kentry_max_waves<Attr, KernelImpl, Args...>);
            }
            else
                return reinterpret_cast<const void*>(
                    &kentry<Attr, MinBlockPerCu, KernelImpl, Args...>);
        }();
        int dev = 0;
        HIP_CHECK_ERROR(hipGetDevice(&dev));
        const bool cached = 0 <= dev && dev < static_cast<int>(per_device.size());
        hipFunction_t fn  = cached ? per_device[dev].load(std::memory_order_relaxed) : nullptr;
        if(fn == nullptr)
        {
            HIP_CHECK_ERROR(hipGetFuncBySymbol(&fn, sym));
            if(cached)
                per_device[dev].store(fn, std::memory_order_relaxed);
        }

        hipLaunchAttribute attrs[1];
        attrs[0].id               = hipLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = cluster_dim.x;
        attrs[0].val.clusterDim.y = cluster_dim.y;
        attrs[0].val.clusterDim.z = cluster_dim.z;

        HIP_LAUNCH_CONFIG config{};
        config.gridDimX       = grid_dim.x;
        config.gridDimY       = grid_dim.y;
        config.gridDimZ       = grid_dim.z;
        config.blockDimX      = block_dim.x;
        config.blockDimY      = block_dim.y;
        config.blockDimZ      = block_dim.z;
        config.sharedMemBytes = static_cast<unsigned int>(lds_byte);
        config.hStream        = s.stream_id_;
        config.attrs          = attrs;
        config.numAttrs       = 1;
        // HIP copies the arguments at launch
        void* params[] = {const_cast<void*>(static_cast<const void*>(&args))...};
        HIP_CHECK_ERROR(hipDrvLaunchKernelEx(&config, fn, params, nullptr));
    };
}
#endif

// Workgroups one cluster can hold on the launch stream's device (or the current device when
// stream == nullptr): at most kMaxClusterWorkgroups, fewer when the device (or the partition it
// runs in) has fewer workgroup processors per shader engine, 1 without cluster launch.
// A launch with a larger cluster fails with hipErrorInvalidClusterSize.
CK_TILE_HOST int get_max_cluster_size(hipStream_t stream = nullptr)
{
    static std::array<std::atomic<int>, kMaxCachedDevices> per_device{};
    const int dev = detail::resolve_device_id(stream);
    if(dev < 0)
        return 1;
    const bool cached = dev < static_cast<int>(per_device.size());
    if(cached)
        if(const int size = per_device[dev].load(std::memory_order_relaxed); size > 0)
            return size;
    int size = 1;
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    hipDeviceProp_t props{};
    if(hipGetDeviceProperties(&props, dev) == hipSuccess && props.clusterLaunch != 0)
    {
        // hipOccupancyMaxPotentialClusterSize queries the current HIP device, so switch
        // temporarily when `stream` targets a peer device.
        int prev_dev      = -1;
        bool switched_dev = false;
        if(hipGetDevice(&prev_dev) == hipSuccess && prev_dev != dev)
        {
            if(hipSetDevice(dev) != hipSuccess)
                return 1;
            switched_dev = true;
        }
        hipLaunchConfig_t config{};
        config.gridDim  = dim3(1);
        config.blockDim = dim3(1);
        int limit       = 0;
        if(hipOccupancyMaxPotentialClusterSize(
               &limit, reinterpret_cast<const void*>(&kentry_cluster_probe<>), &config) ==
               hipSuccess &&
           limit > 1)
            size = std::min(limit, kMaxClusterWorkgroups);
        if(switched_dev)
            (void)hipSetDevice(prev_dev);
    }
#endif
    if(cached)
        per_device[dev].store(size, std::memory_order_relaxed);
    return size;
}

template <typename... Callables>
CK_TILE_HOST void launch_and_check(const stream_config& sc, Callables&&... callables)
{
    // abort the sequence in case of intermediate error
    if(!((static_cast<void>(callables(sc)), hipPeekAtLastError() == hipSuccess) && ...))
    {
        HIP_CHECK_ERROR(hipGetLastError());
    }
}

// Measure the preprocess time during the cold iterations
template <typename TimerType, typename PreprocessFunc>
CK_TILE_HOST double
preprocess_profiling_impl(TimerType timer, const stream_config& s, PreprocessFunc preprocess)
{
    timer.start(s.stream_id_);
    for(int i = 0; i < s.nrepeat_; i++)
    {
        if constexpr(!std::is_same_v<PreprocessFunc, std::nullptr_t>)
        {
            preprocess();
        }
    }
    timer.stop(s.stream_id_);

    return timer.duration() / s.nrepeat_;
}

template <typename TimerType, typename CallablesFunc, typename PreprocessFunc = std::nullptr_t>
CK_TILE_HOST double timing_loop_flush_cache_impl(TimerType timer,
                                                 const stream_config& s,
                                                 CallablesFunc&& callables_func,
                                                 PreprocessFunc preprocess = nullptr)
{
    auto run_flush_cache = [&]() { ck_tile::flush_icache(); };
    // Warm up
    for(int i = 0; i < s.cold_niters_; i++)
    {
        if constexpr(!std::is_same_v<PreprocessFunc, std::nullptr_t>)
        {
            preprocess();
        }
        callables_func();
    }
    // Main timing loop
    int i = 0;
    timer.start(s.stream_id_);
    while(i < s.nrepeat_)
    {
        run_flush_cache();
        if constexpr(!std::is_same_v<PreprocessFunc, std::nullptr_t>)
        {
            preprocess();
        }

        callables_func();
        i++;
    }
    timer.stop(s.stream_id_);
    // Flush cache timing loop
    auto flush_cache_time = preprocess_profiling_impl(gpu_timer{}, s, run_flush_cache);
    if(i == 0)
    {
        return 0.;
    }
    // Exclude flush cache from result
    return (timer.duration() / s.nrepeat_) - flush_cache_time;
}

template <typename TimerType, typename CallablesFunc, typename PreprocessFunc = std::nullptr_t>
CK_TILE_HOST double timing_loop_impl(TimerType timer,
                                     const stream_config& s,
                                     CallablesFunc&& callables_func,
                                     PreprocessFunc preprocess = nullptr)
{
    for(int i = 0; i < s.cold_niters_; i++)
    {
        if constexpr(!std::is_same_v<PreprocessFunc, std::nullptr_t>)
        {
            preprocess();
        }
        callables_func();
    }

    int i = 0;
    timer.start(s.stream_id_);
    while(i < s.nrepeat_)
    {
        if constexpr(!std::is_same_v<PreprocessFunc, std::nullptr_t>)
        {
            preprocess();
        }

        callables_func();
        i++;
    }
    timer.stop(s.stream_id_);

    if(i == 0)
        return 0.;
    return timer.duration() / s.nrepeat_;
}

// clang-format off
/*
 * launch_kernel()
 *
 * this is the function to launch arbitrary number of kernels with optional timer(selected by stream_config)
 * the callables should have signature as "operator()(const stream_config& s){ ... }" to call
 * 
 * the simplest way is pass in a lambda function, with "[=](const stream_config& s){ call_your_kernel_here() }"
 * as signature, for the callable (pay attention to the capture list)
 * 
 * e.g.
 *  ck_tile::launch_kernel(s,
 *                      [=](const stream_config& s){ hipMemset(ptr, 0, size) },
 *                      [=](const stream_config& s){ some_kernel<<<grids, blocks>>>(arg); }
 *                      );
 * 
 * if you use ck_tile kernel, or similiar to this style (structure with "static __device__ operator()(...){}")
 * you can pass your kernel to ck_tile::make_kernel(), which will create a anonymous functor for you,
 * then pass it to ck_tile::launch_kernel()
 * 
 * e.g.
 *  ck_tile::launch_kernel(s,
 *                      ck_tile::make_kernel<T0, B0>(kernel_0{}, grids0, blocks0, 0, kargs0),
 *                      ck_tile::make_kernel<T0, B1>(kernel_1{}, grids1, blocks1, 0, kargs1),
 *                       ...);
 **/
// clang-format on
template <typename... Callables>
CK_TILE_HOST float launch_kernel(const stream_config& s, Callables&&... callables)
{
    static_assert(sizeof...(callables) > 0, "At least one callable is required!");

    if(!s.time_kernel_)
    {
        launch_and_check(s, std::forward<Callables>(callables)...);
        return 0;
    }

    auto callables_func = [&]() { launch_and_check(s, std::forward<Callables>(callables)...); };

    if(s.is_gpu_timer_)
    {
        return timing_loop_impl(gpu_timer{}, s, callables_func);
    }
    else
    {
        return timing_loop_impl(cpu_timer{}, s, callables_func);
    }
}

template <typename PreprocessFunc, typename... Callables>
CK_TILE_HOST float
launch_kernel_time_mask(const stream_config& s, PreprocessFunc preprocess, Callables&&... callables)
{
    static_assert(sizeof...(callables) > 0, "At least one callable is required!");

    if(!s.time_kernel_)
    {
        preprocess();
        launch_and_check(s, std::forward<Callables>(callables)...);
        return 0;
    }

    auto callables_func = [&]() { launch_and_check(s, std::forward<Callables>(callables)...); };

    if(s.is_gpu_timer_)
    {
        return timing_loop_impl(gpu_timer{}, s, callables_func, preprocess);
    }
    else
    {
        return timing_loop_impl(cpu_timer{}, s, callables_func, preprocess);
    }
}

template <typename PreprocessFunc, typename... Callables>
CK_TILE_HOST float launch_kernel_time_mask_flush_cache(const stream_config& s,
                                                       PreprocessFunc preprocess,
                                                       Callables&&... callables)
{
    static_assert(sizeof...(callables) > 0, "At least one callable is required!");

    if(!s.time_kernel_)
    {
        preprocess();
        launch_and_check(s, std::forward<Callables>(callables)...);
        return 0;
    }

    auto callables_func = [&]() { launch_and_check(s, std::forward<Callables>(callables)...); };

    if(s.is_gpu_timer_)
    {
        return timing_loop_flush_cache_impl(gpu_timer{}, s, callables_func, preprocess);
    }
    else
    {
        return timing_loop_flush_cache_impl(cpu_timer{}, s, callables_func, preprocess);
    }
}

} // namespace ck_tile

#if __clang_major__ >= 23
#pragma clang diagnostic pop
#endif
