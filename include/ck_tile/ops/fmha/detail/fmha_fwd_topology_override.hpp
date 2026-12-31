// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(__HIPCC_RTC__)

#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"

#include <cstdint>
#include <optional>
#include <utility>

namespace ck_tile {

namespace detail {
struct FmhaFwdTestStreamOverride
{
    hipStream_t stream   = nullptr;
    std::uint64_t packed = 0ull;
};

inline std::uint64_t& fmha_fwd_test_topology_override_slot()
{
    thread_local std::uint64_t slot = 0ull;
    return slot;
}

inline FmhaFwdTestStreamOverride& fmha_fwd_test_stream_topology_override_slot()
{
    thread_local FmhaFwdTestStreamOverride slot{};
    return slot;
}

inline std::uint64_t pack_test_topology_override(std::uint32_t num_cus,
                                                 std::uint32_t num_xccs,
                                                 std::optional<bool> gfx125_override)
{
    if(num_cus == 0u || num_xccs == 0u)
        return 0ull;
    const std::uint64_t arch_bits =
        gfx125_override.has_value() ? (std::uint64_t{2u} | (*gfx125_override ? 1u : 0u)) : 0ull;
    return (std::uint64_t{1} << 63u) | (arch_bits << 61u) |
           ((static_cast<std::uint64_t>(num_cus) & 0x1fffffffULL) << 32u) |
           static_cast<std::uint64_t>(num_xccs);
}
} // namespace detail

inline void ClearFmhaFwdTestTopologyOverride()
{
    detail::fmha_fwd_test_topology_override_slot()        = 0ull;
    detail::fmha_fwd_test_stream_topology_override_slot() = {};
}

inline bool HasFmhaFwdTestTopologyOverride()
{
    return (detail::fmha_fwd_test_topology_override_slot() >> 63u) != 0u ||
           (detail::fmha_fwd_test_stream_topology_override_slot().packed >> 63u) != 0u;
}

// Bits [0..31]: num_xccs, bits [32..60]: num_cus, bits [61..62]: optional gfx125 arch override
// (00 = query cached device topology / is_gfx125_supported(), 10 = force false, 11 = force true),
// bit 63: active.
inline void SetFmhaFwdTestTopologyOverride(std::uint32_t num_cus,
                                           std::uint32_t num_xccs,
                                           std::optional<bool> gfx125_override = std::nullopt)
{
    detail::fmha_fwd_test_topology_override_slot() =
        detail::pack_test_topology_override(num_cus, num_xccs, gfx125_override);
}

inline std::pair<std::uint32_t, std::uint32_t> GetFmhaFwdCuXccTopology(hipStream_t stream = nullptr)
{
    const auto& s_slot = detail::fmha_fwd_test_stream_topology_override_slot();
    if((s_slot.packed >> 63u) != 0u && stream == s_slot.stream)
    {
        return {static_cast<std::uint32_t>((s_slot.packed >> 32u) & 0x1fffffffULL),
                static_cast<std::uint32_t>(s_slot.packed & 0xffffffffULL)};
    }
    const std::uint64_t packed = detail::fmha_fwd_test_topology_override_slot();
    if((packed >> 63u) != 0u)
    {
        return {static_cast<std::uint32_t>((packed >> 32u) & 0x1fffffffULL),
                static_cast<std::uint32_t>(packed & 0xffffffffULL)};
    }
    return get_num_cus_and_xccs(stream);
}

inline bool IsFmhaFwdGfx125Supported(hipStream_t stream = nullptr)
{
    const auto& s_slot = detail::fmha_fwd_test_stream_topology_override_slot();
    if((s_slot.packed >> 63u) != 0u && stream == s_slot.stream)
    {
        const std::uint64_t arch_bits = (s_slot.packed >> 61u) & 0x3ull;
        if((arch_bits & 0x2ull) != 0u)
            return (arch_bits & 0x1ull) != 0u;
    }
    const std::uint64_t packed = detail::fmha_fwd_test_topology_override_slot();
    if((packed >> 63u) != 0u)
    {
        const std::uint64_t arch_bits = (packed >> 61u) & 0x3ull;
        if((arch_bits & 0x2ull) != 0u)
            return (arch_bits & 0x1ull) != 0u;
    }
    if(const auto topo = detail::get_cached_device_topology(stream); topo.has_value())
        return topo->is_gfx125;
    return is_gfx125_supported(stream);
}

class ScopedFmhaFwdTestTopologyOverride
{
    public:
    ScopedFmhaFwdTestTopologyOverride(std::uint32_t num_cus,
                                      std::uint32_t num_xccs,
                                      std::optional<bool> gfx125_override = std::nullopt)
        : prev_(detail::fmha_fwd_test_topology_override_slot())
    {
        SetFmhaFwdTestTopologyOverride(num_cus, num_xccs, gfx125_override);
    }
    ~ScopedFmhaFwdTestTopologyOverride() { detail::fmha_fwd_test_topology_override_slot() = prev_; }
    ScopedFmhaFwdTestTopologyOverride(const ScopedFmhaFwdTestTopologyOverride&)            = delete;
    ScopedFmhaFwdTestTopologyOverride& operator=(const ScopedFmhaFwdTestTopologyOverride&) = delete;

    private:
    std::uint64_t prev_;
};

class ScopedFmhaFwdTestStreamTopologyOverride
{
    public:
    ScopedFmhaFwdTestStreamTopologyOverride(hipStream_t stream,
                                            std::uint32_t num_cus,
                                            std::uint32_t num_xccs,
                                            std::optional<bool> gfx125_override = std::nullopt)
        : prev_(detail::fmha_fwd_test_stream_topology_override_slot())
    {
        detail::fmha_fwd_test_stream_topology_override_slot() = {
            stream, detail::pack_test_topology_override(num_cus, num_xccs, gfx125_override)};
    }
    ~ScopedFmhaFwdTestStreamTopologyOverride()
    {
        detail::fmha_fwd_test_stream_topology_override_slot() = prev_;
    }
    ScopedFmhaFwdTestStreamTopologyOverride(const ScopedFmhaFwdTestStreamTopologyOverride&) =
        delete;
    ScopedFmhaFwdTestStreamTopologyOverride&
    operator=(const ScopedFmhaFwdTestStreamTopologyOverride&) = delete;

    private:
    detail::FmhaFwdTestStreamOverride prev_;
};

namespace detail {
inline int& fmha_fwd_test_max_cluster_override_slot()
{
    thread_local int slot = -1;
    return slot;
}
} // namespace detail

// Test-only thread-local max-cluster-size hook consulted by generated fmha_fwd dispatch
// constraints and MakeKargs() cluster-size selection (to simulate smaller max_cluster_size
// devices such as 2 or 3 on 4-cluster hardware). Does not alter real HIP device capabilities;
// overrides exceeding the physical device's get_max_cluster_size() are invalid for GPU launches.
inline int GetFmhaFwdMaxClusterSize(hipStream_t stream = nullptr)
{
    const int override_val = detail::fmha_fwd_test_max_cluster_override_slot();
    if(override_val >= 1)
        return override_val;
    return ck_tile::get_max_cluster_size(stream);
}

// RAII guard installing a thread-local GetFmhaFwdMaxClusterSize() override for unit tests.
class ScopedFmhaFwdTestMaxClusterOverride
{
    public:
    explicit ScopedFmhaFwdTestMaxClusterOverride(int max_cluster)
        : prev_(detail::fmha_fwd_test_max_cluster_override_slot())
    {
        detail::fmha_fwd_test_max_cluster_override_slot() = max_cluster;
    }
    ~ScopedFmhaFwdTestMaxClusterOverride()
    {
        detail::fmha_fwd_test_max_cluster_override_slot() = prev_;
    }
    ScopedFmhaFwdTestMaxClusterOverride(const ScopedFmhaFwdTestMaxClusterOverride&) = delete;
    ScopedFmhaFwdTestMaxClusterOverride&
    operator=(const ScopedFmhaFwdTestMaxClusterOverride&) = delete;

    private:
    int prev_;
};

} // namespace ck_tile

#endif
