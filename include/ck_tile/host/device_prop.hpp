// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#ifndef __HIPCC_RTC__
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <hip/hip_runtime.h>

namespace ck_tile {

constexpr unsigned int fnv1a_hash(std::string_view str, unsigned int h = 2166136261u)
{
    return str.empty() ? h
                       : fnv1a_hash(str.substr(1),
                                    (h ^ static_cast<unsigned char>(str.front())) * 16777619u);
}

namespace detail {
inline std::string normalize_device_arch_name(std::string_view raw_name)
{
    const auto name = raw_name.substr(0, raw_name.find(':'));
    switch(fnv1a_hash(name))
    {
    // https://github.com/ROCm/MIOpen/blob/8498875aef84878e04c1eabefdf6571514891086/src/target_properties.cpp#L40
    case fnv1a_hash("Ellesmere"):
    case fnv1a_hash("Baffin"):
    case fnv1a_hash("RacerX"):
    case fnv1a_hash("Polaris10"):
    case fnv1a_hash("Polaris11"):
    case fnv1a_hash("Tonga"):
    case fnv1a_hash("Fiji"):
    case fnv1a_hash("gfx800"):
    case fnv1a_hash("gfx802"):
    case fnv1a_hash("gfx804"): return "gfx803";
    case fnv1a_hash("Vega10"):
    case fnv1a_hash("gfx901"): return "gfx900";
    case fnv1a_hash("10.3.0 Sienna_Cichlid 18"): return "gfx1030";
    default: return std::string(name);
    }
}

inline bool is_gfx125_arch_name(std::string_view arch_name)
{
    return arch_name == "gfx1250" || arch_name == "gfx1251" || arch_name == "gfx1250-strict";
}

// Default stream tokens are bound to the calling thread's live current device rather than a
// concrete hipStream_t object that hipStreamGetDevice can dereference.
inline bool is_default_stream(hipStream_t stream)
{
    return stream == nullptr || stream == hipStreamLegacy || stream == hipStreamPerThread;
}

// Resolves the target HIP device ordinal for a launch stream. Seeds dev to -1 so a runtime that
// reports hipSuccess without writing the out-parameter cannot masquerade as device 0, and clears
// any sticky HIP error if hipStreamGetDevice rejects a synthetic stream before falling back to
// hipGetDevice.
inline int resolve_device_id(hipStream_t stream = nullptr)
{
    int dev = -1;
    if(!is_default_stream(stream))
    {
        if(hipStreamGetDevice(stream, &dev) == hipSuccess && dev >= 0)
            return dev;
        (void)hipGetLastError();
    }
    dev = -1;
    if(hipGetDevice(&dev) != hipSuccess || dev < 0)
        return -1;
    return dev;
}

inline constexpr int kFastDeviceCacheSize = 256;

struct DeviceInfo
{
    std::uint32_t num_cus  = 0u;
    std::uint32_t num_xccs = 0u;
    bool is_gfx125         = false;
    std::string arch_name{};
};

struct DeviceInfoCache
{
    std::atomic<const DeviceInfo*> fast_cache[kFastDeviceCacheSize]{};
    std::mutex mtx{};
    std::deque<DeviceInfo> fast_storage{};
    std::unordered_map<int, DeviceInfo> overflow_cache{};

    template <typename QueryFn>
    const DeviceInfo* get_or_populate(int dev, QueryFn&& query_fn)
    {
        if(dev < 0)
            return nullptr;
        if(dev < kFastDeviceCacheSize)
        {
            if(const DeviceInfo* cached = fast_cache[dev].load(std::memory_order_acquire);
               cached != nullptr)
            {
                return cached;
            }
        }
        const std::lock_guard<std::mutex> lock(mtx);
        if(dev < kFastDeviceCacheSize)
        {
            if(const DeviceInfo* cached = fast_cache[dev].load(std::memory_order_relaxed);
               cached != nullptr)
            {
                return cached;
            }
        }
        else if(const auto it = overflow_cache.find(dev); it != overflow_cache.end())
        {
            return &it->second;
        }

        std::optional<DeviceInfo> queried = query_fn(dev);
        if(!queried.has_value())
            return nullptr;
        if(dev < kFastDeviceCacheSize)
        {
            fast_storage.push_back(std::move(*queried));
            const DeviceInfo* stored = &fast_storage.back();
            fast_cache[dev].store(stored, std::memory_order_release);
            return stored;
        }
        return &overflow_cache.emplace(dev, std::move(*queried)).first->second;
    }
};

inline std::optional<DeviceInfo> query_live_device_info(int dev)
{
    hipDeviceProp_t props{};
    if(hipGetDeviceProperties(&props, dev) != hipSuccess)
        return std::nullopt;
    int cus = props.multiProcessorCount;
    if(cus <= 0)
        (void)hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev);
    int xccs = 1;
    if(hipDeviceGetAttribute(&xccs, hipDeviceAttributeNumberOfXccs, dev) != hipSuccess || xccs <= 0)
        xccs = 1;
    std::string arch  = normalize_device_arch_name(props.gcnArchName);
    const bool gfx125 = is_gfx125_arch_name(arch);
    return DeviceInfo{cus > 0 ? static_cast<std::uint32_t>(cus) : 0u,
                      static_cast<std::uint32_t>(xccs),
                      gfx125,
                      std::move(arch)};
}

inline DeviceInfoCache& live_device_info_cache()
{
    static DeviceInfoCache cache{};
    return cache;
}
} // namespace detail

inline std::string get_device_name(hipStream_t stream)
{
    const detail::DeviceInfo* info = detail::live_device_info_cache().get_or_populate(
        detail::resolve_device_id(stream), detail::query_live_device_info);
    return info != nullptr ? info->arch_name : std::string();
}

inline std::string get_device_name() { return get_device_name(nullptr); }

inline int get_device_revision()
{
    hipDeviceProp_t props{};
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
    {
        return -1; // Error: cannot get device
    }
    status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
    {
        return -1; // Error: cannot get device properties
    }
    return props.asicRevision;
}

inline bool is_gfx11_supported()
{
    return get_device_name() == "gfx1100" || get_device_name() == "gfx1101" ||
           get_device_name() == "gfx1102" || get_device_name() == "gfx1103" ||
           get_device_name() == "gfx1150" || get_device_name() == "gfx1151" ||
           get_device_name() == "gfx1152" || get_device_name() == "gfx1153";
}

inline bool is_gfx117_supported()
{
    return get_device_name() == "gfx1170" || get_device_name() == "gfx1171";
}

inline bool is_gfx120_supported()
{
    return get_device_name() == "gfx1200" || get_device_name() == "gfx1201";
}

inline bool is_gfx95_supported() { return get_device_name() == "gfx950"; }

// "gfx1250-strict" is the same silicon with the non-architected instructions withheld, so every
// gfx125-gated host dispatch applies to it unchanged. It reaches here as a distinct processor
// name rather than a target-id feature: get_device_name() strips a ":xnack+"-style suffix, but
// "-strict" is part of the name itself and survives. The rest of the tree already treats the two
// as one target -- CMakeLists.txt maps both to device id 0x1250, and config.hpp folds
// __gfx1250_strict__ into __gfx125__ -- so an exact compare here is what leaves a strict device
// looking unsupported to the host while its kernels are perfectly loadable.
inline bool is_gfx125_supported(hipStream_t stream)
{
    const std::string name = get_device_name(stream);
    return detail::is_gfx125_arch_name(name);
}

inline bool is_gfx125_supported() { return is_gfx125_supported(nullptr); }

inline bool is_gfx12_supported() { return is_gfx120_supported() || is_gfx125_supported(); }

inline size_t get_num_cus(hipStream_t stream)
{
    hipDeviceProp_t props{};
    const int device = detail::resolve_device_id(stream);
    if(device < 0)
    {
        return 0;
    }
    auto status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
    {
        return 0;
    }
    return static_cast<size_t>(props.multiProcessorCount);
}

inline size_t get_num_cus() { return get_num_cus(nullptr); }

inline size_t get_num_xccs(hipStream_t stream)
{
    int num_xccs     = 1;
    const int device = detail::resolve_device_id(stream);
    if(device < 0)
    {
        return 0;
    }
    auto status = hipDeviceGetAttribute(&num_xccs, hipDeviceAttributeNumberOfXccs, device);
    if(status == hipSuccess)
    {
        return num_xccs;
    }
    return 1;
}

inline size_t get_num_xccs() { return get_num_xccs(nullptr); }

namespace detail {
struct DeviceTopology
{
    std::uint32_t num_cus  = 0u;
    std::uint32_t num_xccs = 0u;
    bool is_gfx125         = false;
};

inline std::optional<DeviceTopology> get_cached_device_topology(hipStream_t stream = nullptr)
{
    const DeviceInfo* info =
        live_device_info_cache().get_or_populate(resolve_device_id(stream), query_live_device_info);
    if(info == nullptr || info->num_cus == 0u)
        return std::nullopt;
    return DeviceTopology{info->num_cus, info->num_xccs, info->is_gfx125};
}
} // namespace detail

inline std::pair<std::uint32_t, std::uint32_t> get_num_cus_and_xccs(hipStream_t stream = nullptr)
{
    if(const auto topo = detail::get_cached_device_topology(stream); topo.has_value())
        return {topo->num_cus, topo->num_xccs};
    return {static_cast<std::uint32_t>(get_num_cus(stream)),
            static_cast<std::uint32_t>(get_num_xccs(stream))};
}
} // namespace ck_tile

#endif
