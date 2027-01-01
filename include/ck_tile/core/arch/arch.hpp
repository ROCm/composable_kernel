// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Address Space for AMDGCN
// https://llvm.org/docs/AMDGPUUsage.html#address-space

#include "ck_tile/core/arch/amd_buffer_addressing.hpp"
#include "ck_tile/core/arch/amd_buffer_addressing_builtins.hpp"
#include "ck_tile/core/config.hpp"
#include "ck_tile/core/numeric/integer.hpp"
#include "ck_tile/core/numeric/integral_constant.hpp"
#include "ck_tile/core/utility/type_traits.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdio.h>
#include <string>
#include <type_traits>

#if __has_include(<concepts>)
#define CK_TILE_CONCEPTS_HEADER 1
#else
#define CK_TILE_CONCEPTS_HEADER 0
#endif //__has_include(<concepts>)

#if defined(__cpp_concepts) && __cpp_concepts >= 201907L
#define CK_TILE_CONCEPTS 1
#else
#define CK_TILE_CONCEPTS 0
#endif // defined(__cpp_concepts) && __cpp_concepts >= 201907L

#define CK_TILE_S_CNT_MAX 0b1100'1111'0111'1111
#define CK_TILE_VMCNT(cnt)                                              \
    ([]() { static_assert(!((cnt) >> 6), "VMCNT only has 6 bits"); }(), \
     ((cnt) & 0b1111) | (((cnt) & 0b110000) << 10))
#define CK_TILE_EXPCNT(cnt) \
    ([]() { static_assert(!((cnt) >> 3), "EXP only has 3 bits"); }(), ((cnt) << 4))
#define CK_TILE_LGKMCNT(cnt) \
    ([]() { static_assert(!((cnt) >> 4), "LGKM only has 4 bits"); }(), ((cnt) << 8))

// When USE_NEW_UNIFIED_FRAMEWORK is 1, we replace all WarpGemms with MmaPipelines from the new
// unified framework. This means WarpGemmDispatcher will use the UnificationDispatcher instead of
// the regular Dispatcher. Furthermore, named WarpGemms like WarpGemmMfmaF32F32F32M16N16K4 will also
// get rerouted to the UnificationDispatcher. The latter is necessary because some pipelines bypass
// the WarpGemmDispatcher in favor of directly using named WarpGemms.
#ifndef USE_NEW_UNIFIED_FRAMEWORK
#define USE_NEW_UNIFIED_FRAMEWORK 1
#endif

namespace ck_tile {

template <typename, bool>
struct safe_underlying_type;

template <typename T>
struct safe_underlying_type<T, true>
{
    using type = std::underlying_type_t<T>;
};

template <typename T>
struct safe_underlying_type<T, false>
{
    using type = void;
};

template <typename T>
using safe_underlying_type_t = typename safe_underlying_type<T, std::is_enum<T>::value>::type;

enum struct address_space_enum : std::uint16_t
{
    generic = 0,
    global,
    lds,
    sgpr,
    constant,
    vgpr
};

enum struct memory_operation_enum : std::uint16_t
{
    set = 0,
    atomic_add,
    atomic_max,
    add
};

namespace core::arch {

/**
 * @enum amdgcn_target_id
 * @brief Defines constants for AMDGCN architecture target IDs
 */
enum struct amdgcn_target_id
{
    GFX908          = 0x0908, // MI-100...
    GFX90A          = 0x090A,
    GFX942          = 0x0942,
    GFX950          = 0x0950,
    GFX1030         = 0x1030,
    GFX1031         = 0x1031,
    GFX1032         = 0x1032,
    GFX1033         = 0x1033,
    GFX1034         = 0x1034,
    GFX1035         = 0x1035,
    GFX1036         = 0x1036,
    GFX103_GENERIC  = 0x103F,
    GFX1100         = 0x1100,
    GFX1101         = 0x1101,
    GFX1102         = 0x1102,
    GFX1103         = 0x1103,
    GFX1150         = 0x1150,
    GFX1151         = 0x1151,
    GFX1152         = 0x1152,
    GFX1251         = 0x1251,
    GFX1153         = 0x1153,
    GFX11_GENERIC   = 0x11FF,
    GFX1170         = 0x1170,
    GFX1171         = 0x1171,
    GFX11_7_GENERIC = 0x117F,
    GFX1200         = 0x1200,
    GFX1201         = 0x1201,
    GFX12_GENERIC   = 0x12FF,
    GFX1250         = 0x1250,
    AMDGCN_SPIRV    = 0xFFFF, // Target-agnostic SPIR-V (JIT to native at runtime)
    HOST            = 0x0000,
};

// to_string methods for enum classes
CK_TILE_HOST_DEVICE constexpr const char* to_string(amdgcn_target_id target_id)
{
    switch(target_id)
    {
    case amdgcn_target_id::GFX908: return "GFX908";
    case amdgcn_target_id::GFX90A: return "GFX90A";
    case amdgcn_target_id::GFX942: return "GFX942";
    case amdgcn_target_id::GFX950: return "GFX950";
    case amdgcn_target_id::GFX1030: return "GFX1030";
    case amdgcn_target_id::GFX1031: return "GFX1031";
    case amdgcn_target_id::GFX1032: return "GFX1032";
    case amdgcn_target_id::GFX1033: return "GFX1033";
    case amdgcn_target_id::GFX1034: return "GFX1034";
    case amdgcn_target_id::GFX1035: return "GFX1035";
    case amdgcn_target_id::GFX1036: return "GFX1036";
    case amdgcn_target_id::GFX103_GENERIC: return "GFX103_GENERIC";
    case amdgcn_target_id::GFX1100: return "GFX1100";
    case amdgcn_target_id::GFX1101: return "GFX1101";
    case amdgcn_target_id::GFX1102: return "GFX1102";
    case amdgcn_target_id::GFX1103: return "GFX1103";
    case amdgcn_target_id::GFX1150: return "GFX1150";
    case amdgcn_target_id::GFX1151: return "GFX1151";
    case amdgcn_target_id::GFX1152: return "GFX1152";
    case amdgcn_target_id::GFX1153: return "GFX1153";
    case amdgcn_target_id::GFX11_GENERIC: return "GFX11_GENERIC";
    case amdgcn_target_id::GFX1170: return "GFX1170";
    case amdgcn_target_id::GFX1171: return "GFX1171";
    case amdgcn_target_id::GFX11_7_GENERIC: return "GFX11_7_GENERIC";
    case amdgcn_target_id::GFX1200: return "GFX1200";
    case amdgcn_target_id::GFX1201: return "GFX1201";
    case amdgcn_target_id::GFX12_GENERIC: return "GFX12_GENERIC";
    case amdgcn_target_id::GFX1250: return "GFX1250";
    case amdgcn_target_id::GFX1251: return "GFX1251";
    case amdgcn_target_id::AMDGCN_SPIRV: return "AMDGCN_SPIRV";
    case amdgcn_target_id::HOST: return "HOST";
    }
    __builtin_unreachable();
}

enum struct amdgcn_target_family_id
{
    GFX9    = 0x09,
    GFX10_3 = 0x10,
    GFX11   = 0x11,
    GFX117  = 0x117,
    GFX12   = 0x12,
    // GFX1250 is its own standalone family. Although it shares the RDNA architecture with the
    // GFX12 family, its MMA builtins and data-type ABI differ, so it must not be treated as a
    // GFX12-family device (which would incorrectly enable the legacy GFX12 WMMA specializations).
    GFX1250 = 0x1250,
    GFX1251 = 0x1251,
    HOST    = 0x00,
};

// to_string methods for enum classes
CK_TILE_HOST_DEVICE constexpr const char* to_string(amdgcn_target_family_id family_id)
{
    switch(family_id)
    {
    case amdgcn_target_family_id::GFX9: return "GFX9";
    case amdgcn_target_family_id::GFX10_3: return "GFX10_3";
    case amdgcn_target_family_id::GFX11: return "GFX11";
    case amdgcn_target_family_id::GFX117: return "GFX117";
    case amdgcn_target_family_id::GFX12: return "GFX12";
    case amdgcn_target_family_id::GFX1250: return "GFX1250";
    case amdgcn_target_family_id::GFX1251: return "GFX1251";
    case amdgcn_target_family_id::HOST: return "HOST";
    }
    __builtin_unreachable();
}

enum struct amdgcn_target_arch_id
{
    CDNA = 0x01,
    RDNA = 0x02,
    HOST = 0x00,
};

// to_string methods for enum classes
CK_TILE_HOST_DEVICE constexpr const char* to_string(amdgcn_target_arch_id arch_id)
{
    switch(arch_id)
    {
    case amdgcn_target_arch_id::CDNA: return "CDNA";
    case amdgcn_target_arch_id::RDNA: return "RDNA";
    case amdgcn_target_arch_id::HOST: return "HOST";
    }
    __builtin_unreachable();
}

enum struct amdgcn_target_wave_size_id
{
    WAVE32 = 32u,
    WAVE64 = 64u,
    HOST   = 64u, // TODO: Is this correct? Should the host default to 64 or 1?
};

#if 1 //__cplusplus <= 201703L

template <amdgcn_target_id TargetId             = amdgcn_target_id::HOST,
          amdgcn_target_family_id FamilyId      = amdgcn_target_family_id::HOST,
          amdgcn_target_arch_id ArchId          = amdgcn_target_arch_id::HOST,
          amdgcn_target_wave_size_id WaveSizeId = amdgcn_target_wave_size_id::HOST>
struct amdgcn_target
{
    static constexpr amdgcn_target_id TARGET_ID              = TargetId;
    static constexpr amdgcn_target_family_id FAMILY_ID       = FamilyId;
    static constexpr amdgcn_target_arch_id ARCH_ID           = ArchId;
    static constexpr amdgcn_target_wave_size_id WAVE_SIZE_ID = WaveSizeId;
};

template <amdgcn_target_id TargetId,
          amdgcn_target_family_id FamilyId,
          amdgcn_target_arch_id ArchId,
          amdgcn_target_wave_size_id WaveSizeId>
CK_TILE_HOST_DEVICE void
print(amdgcn_target<TargetId, FamilyId, ArchId, WaveSizeId> const& targetObj)
{
    printf("CompilerTarget TARGET_ID                : %s\n", to_string(targetObj.TARGET_ID));
    printf("               FAMILY_ID                : %s\n", to_string(targetObj.FAMILY_ID));
    printf("               ARCH_ID                  : %s\n", to_string(targetObj.ARCH_ID));
    printf("               WAVE_SIZE_ID             : %d\n",
           static_cast<int>(targetObj.WAVE_SIZE_ID));
}

template <amdgcn_target_id targetId>
static constexpr auto make_amdgcn_gfx9_target()
{
    return amdgcn_target<targetId,
                         amdgcn_target_family_id::GFX9,
                         amdgcn_target_arch_id::CDNA,
                         amdgcn_target_wave_size_id::WAVE64>{};
}

template <amdgcn_target_id targetId>
static constexpr auto make_amdgcn_gfx10_3_target()
{
    return amdgcn_target<targetId,
                         amdgcn_target_family_id::GFX10_3,
                         amdgcn_target_arch_id::RDNA,
                         amdgcn_target_wave_size_id::WAVE32>{};
}

template <amdgcn_target_id targetId>
static constexpr auto make_amdgcn_gfx11_target()
{
    return amdgcn_target<targetId,
                         amdgcn_target_family_id::GFX11,
                         amdgcn_target_arch_id::RDNA,
                         amdgcn_target_wave_size_id::WAVE32>{};
}

template <amdgcn_target_id targetId>
static constexpr auto make_amdgcn_gfx117_target()
{
    return amdgcn_target<targetId,
                         amdgcn_target_family_id::GFX117,
                         amdgcn_target_arch_id::RDNA,
                         amdgcn_target_wave_size_id::WAVE32>{};
}

template <amdgcn_target_id targetId>
static constexpr auto make_amdgcn_gfx12_target()
{
    return amdgcn_target<targetId,
                         amdgcn_target_family_id::GFX12,
                         amdgcn_target_arch_id::RDNA,
                         amdgcn_target_wave_size_id::WAVE32>{};
}

// SPIR-V target: target-agnostic, JIT-compiled to native at runtime.
// Defaults to WAVE32 (conservative minimum across all supported targets).
static constexpr auto make_amdgcn_spirv_target()
{
    return amdgcn_target<amdgcn_target_id::AMDGCN_SPIRV,
                         amdgcn_target_family_id::HOST,
                         amdgcn_target_arch_id::HOST,
                         amdgcn_target_wave_size_id::WAVE32>{};
}

template <amdgcn_target_id targetId>
static constexpr auto make_amdgcn_gfx1250_target()
{
    return amdgcn_target<targetId,
                         amdgcn_target_family_id::GFX1250,
                         amdgcn_target_arch_id::CDNA,
                         amdgcn_target_wave_size_id::WAVE32>{};
}

template <amdgcn_target_id targetId>
static constexpr auto make_amdgcn_gfx1251_target()
{
    return amdgcn_target<targetId,
                         amdgcn_target_family_id::GFX1251,
                         amdgcn_target_arch_id::CDNA,
                         amdgcn_target_wave_size_id::WAVE32>{};
}

template <typename CompilerTarget, amdgcn_target_id... TargetIds>
static constexpr auto is_target_id_any_of()
{
    return is_any_value_of(CompilerTarget::TARGET_ID, TargetIds...);
}

template <typename CompilerTarget, amdgcn_target_family_id... FamilyIds>
static constexpr auto is_target_family_any_of()
{
    return is_any_value_of(CompilerTarget::FAMILY_ID, FamilyIds...);
}

template <typename CompilerTarget>
static constexpr bool is_target_family_gfx9()
{
    return CompilerTarget::FAMILY_ID == amdgcn_target_family_id::GFX9;
}

template <typename CompilerTarget>
static constexpr bool is_target_family_gfx10_3()
{
    return CompilerTarget::FAMILY_ID == amdgcn_target_family_id::GFX10_3;
}

template <typename CompilerTarget>
static constexpr bool is_target_family_gfx11()
{
    return CompilerTarget::FAMILY_ID == amdgcn_target_family_id::GFX11;
}

template <typename CompilerTarget>
static constexpr bool is_target_family_gfx117()
{
    return is_target_id_any_of<CompilerTarget,
                               amdgcn_target_id::GFX1170,
                               amdgcn_target_id::GFX1171,
                               amdgcn_target_id::GFX11_7_GENERIC>();
}

template <typename CompilerTarget>
static constexpr bool is_target_family_gfx12()
{
    return CompilerTarget::FAMILY_ID == amdgcn_target_family_id::GFX12;
}

template <typename CompilerTarget>
static constexpr bool is_target_family_gfx1250()
{
    return CompilerTarget::FAMILY_ID == amdgcn_target_family_id::GFX1250;
}

template <typename CompilerTarget>
static constexpr bool is_target_family_gfx1251()
{
    return CompilerTarget::FAMILY_ID == amdgcn_target_family_id::GFX1251;
}

template <typename CompilerTarget>
static constexpr bool is_target_arch_cdna()
{
    return CompilerTarget::ARCH_ID == amdgcn_target_arch_id::CDNA;
}

template <typename CompilerTarget>
static constexpr bool is_target_arch_rdna()
{
    return CompilerTarget::ARCH_ID == amdgcn_target_arch_id::RDNA;
}

template <typename CompilerTarget>
static constexpr bool is_target_wave_size_32()
{
    return CompilerTarget::WAVE_SIZE_ID == amdgcn_target_wave_size_id::WAVE32;
}

template <typename CompilerTarget>
static constexpr bool is_target_wave_size_64()
{
    return CompilerTarget::WAVE_SIZE_ID == amdgcn_target_wave_size_id::WAVE64;
}

// Helper to map compiler state to target arch id

#define MAP_COMPILER_STATE_TO_GFX9_TARGET(COMPILER_STATE, TARGET_ID)   \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)         \
    {                                                                  \
        return make_amdgcn_gfx9_target<amdgcn_target_id::TARGET_ID>(); \
    }                                                                  \
    else

#define MAP_COMPILER_STATE_TO_GFX10_3_TARGET(COMPILER_STATE, TARGET_ID)   \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)            \
    {                                                                     \
        return make_amdgcn_gfx10_3_target<amdgcn_target_id::TARGET_ID>(); \
    }                                                                     \
    else

#define MAP_COMPILER_STATE_TO_GFX11_TARGET(COMPILER_STATE, TARGET_ID)   \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)          \
    {                                                                   \
        return make_amdgcn_gfx11_target<amdgcn_target_id::TARGET_ID>(); \
    }                                                                   \
    else

#define MAP_COMPILER_STATE_TO_GFX12_TARGET(COMPILER_STATE, TARGET_ID)   \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)          \
    {                                                                   \
        return make_amdgcn_gfx12_target<amdgcn_target_id::TARGET_ID>(); \
    }                                                                   \
    else

#define MAP_COMPILER_STATE_TO_GFX1250_TARGET(COMPILER_STATE, TARGET_ID)   \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)            \
    {                                                                     \
        return make_amdgcn_gfx1250_target<amdgcn_target_id::TARGET_ID>(); \
    }                                                                     \
    else

#define MAP_COMPILER_STATE_TO_GFX1251_TARGET(COMPILER_STATE, TARGET_ID)   \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)            \
    {                                                                     \
        return make_amdgcn_gfx1251_target<amdgcn_target_id::TARGET_ID>(); \
    }                                                                     \
    else

/**
 * @brief Returns the amdgcn_target of the current compiler pass.
 * @note This is where we tie the compiler state to our internal target architecture representation
 * at compile time.
 */
constexpr auto get_compiler_target()
{
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX908, GFX908);
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX90A, GFX90A);
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX942, GFX942);
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX950, GFX950);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1030, GFX1030);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1031, GFX1031);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1032, GFX1032);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1033, GFX1033);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1034, GFX1034);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1035, GFX1035);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1036, GFX1036);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX10_3_GENERIC, GFX103_GENERIC);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1100, GFX1100);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1101, GFX1101);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1102, GFX1102);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1103, GFX1103);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1150, GFX1150);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1151, GFX1151);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1152, GFX1152);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1153, GFX1153);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX11_GENERIC, GFX11_GENERIC);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1170, GFX1170);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1171, GFX1171);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX11_7_GENERIC, GFX11_7_GENERIC);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1200, GFX1200);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1201, GFX1201);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX12_GENERIC, GFX12_GENERIC);
    MAP_COMPILER_STATE_TO_GFX1250_TARGET(CK_TILE_ARCH_GFX1250, GFX1250);
    MAP_COMPILER_STATE_TO_GFX1251_TARGET(CK_TILE_ARCH_GFX1251, GFX1251);

    // SPIR-V: target-agnostic, resolved at runtime
    if constexpr(amdgcn_compiler_target_state::CK_TILE_ARCH_SPIRV)
    {
        return make_amdgcn_spirv_target();
    }
    else
        // Return HOST by default
        if constexpr(amdgcn_compiler_target_state::CK_TILE_HOST_COMPILE)
        {
            return amdgcn_target<>{};
        }
}

/**
 * @brief Returns the amdgcn_target of the target GPU architecture, as defined at configuration
 * time.
 * @note This is a workaround because there are a lot of cases in CK Tile where the host code
 * inspects Device constructions like WarpGemm, and we need to get the version that *will* be used
 * on the device. This is a big kludge and we need to figure out a better solution. Also this util
 * will always pick the *first* cmakelists target arch, so there will be issues when compiling for
 * multiple target architectures.
 */
// Every tier below must be a whole-translation-unit `-D` macro: this selects a template argument
// type, so a device-pass-only `__gfx*__` tier would make the host and device passes instantiate
// different types. The CK_USE_GFX* tier is family-coarse and picks a representative target.
#if defined(CK_CMAKE_GPU_TARGET_IDS)
#define CK_TILE_GPU_TARGET_IDS CK_CMAKE_GPU_TARGET_IDS
#elif USE_NEW_UNIFIED_FRAMEWORK
#pragma message(                                                                             \
    "ck_tile: no GPU target known at compile time; falling back to the current pass's "      \
    "target, which makes the host pass see HOST and the device pass see the real arch. "     \
    "Pass -DCK_CMAKE_GPU_TARGET_IDS=0x0942 (gfx942), or -DCK_USE_GFX94 / -DCK_USE_GFX950 / " \
    "-DCK_USE_GFX1250, so both passes agree.")
#endif

// Note: The trivial template and always_false_v are necessary to avoid triggering the first static
// assert. Without this trick the static assert would be triggered regardless of the value of "id".
template <typename = void>
static constexpr auto getCMakeCompilerTarget()
{
    using ck_tile::core::arch::amdgcn_target_id;
#ifdef CK_TILE_GPU_TARGET_IDS
    constexpr uint32_t ids[] = {CK_TILE_GPU_TARGET_IDS};
    constexpr amdgcn_target_id id =
        static_cast<amdgcn_target_id>(ids[0]); // We pick the *first* target arch. TODO.

    if constexpr(id == amdgcn_target_id::GFX908 || id == amdgcn_target_id::GFX90A ||
                 id == amdgcn_target_id::GFX942 || id == amdgcn_target_id::GFX950)
    {
        return make_amdgcn_gfx9_target<id>();
    }
    else if constexpr(id == amdgcn_target_id::GFX1030 || id == amdgcn_target_id::GFX1031 ||
                      id == amdgcn_target_id::GFX1032 || id == amdgcn_target_id::GFX1033 ||
                      id == amdgcn_target_id::GFX1034 || id == amdgcn_target_id::GFX1035 ||
                      id == amdgcn_target_id::GFX1036 || id == amdgcn_target_id::GFX103_GENERIC)
    {
        return make_amdgcn_gfx10_3_target<id>();
    }
    else if constexpr(id == amdgcn_target_id::GFX1100 || id == amdgcn_target_id::GFX1101 ||
                      id == amdgcn_target_id::GFX1102 || id == amdgcn_target_id::GFX1103 ||
                      id == amdgcn_target_id::GFX1150 || id == amdgcn_target_id::GFX1151 ||
                      id == amdgcn_target_id::GFX1152 || id == amdgcn_target_id::GFX1153 ||
                      id == amdgcn_target_id::GFX11_GENERIC)
    {
        return make_amdgcn_gfx11_target<id>();
    }
    else if constexpr(id == amdgcn_target_id::GFX1170 || id == amdgcn_target_id::GFX1171 ||
                      id == amdgcn_target_id::GFX11_7_GENERIC || id == amdgcn_target_id::GFX1200 ||
                      id == amdgcn_target_id::GFX1201 || id == amdgcn_target_id::GFX12_GENERIC)
    {
        return make_amdgcn_gfx12_target<id>();
    }
    else if constexpr(id == amdgcn_target_id::GFX1250)
    {
        return make_amdgcn_gfx1250_target<id>();
    }
    else if constexpr(id == amdgcn_target_id::GFX1251)
    {
        return make_amdgcn_gfx1251_target<id>();
    }
    else
    {
#if USE_NEW_UNIFIED_FRAMEWORK // Avoid hard errors for third parties including arch.hpp
        static_assert(always_false_v<decltype(id)>,
                      "CK_TILE_GPU_TARGET_IDS[0] is HOST or UNKNOWN!\n");
#endif
        return amdgcn_target<>{}; // By default, return HOST target.
    }
#else
    // No configure-time target: fall back to the current pass. Host and device therefore
    // disagree, so any type selected from this result differs between the two passes.
    return get_compiler_target();
#endif
}

// Cleanup
#undef MAP_COMPILER_STATE_TO_GFX9_TARGET
#undef MAP_COMPILER_STATE_TO_GFX10_3_TARGET
#undef MAP_COMPILER_STATE_TO_GFX11_TARGET
#undef MAP_COMPILER_STATE_TO_GFX12_TARGET
#undef MAP_COMPILER_STATE_TO_GFX1250_TARGET
#undef MAP_COMPILER_STATE_TO_GFX1251_TARGET

// Sanity check: device compile must have a valid target architecture
static_assert(!amdgcn_compiler_target_state::CK_TILE_DEVICE_COMPILE ||
                  get_compiler_target().TARGET_ID != amdgcn_target_id::HOST,
              "Device compile must have a valid target device architecture");

// Sanity check: host compile must have HOST target architecture
static_assert(!amdgcn_compiler_target_state::CK_TILE_HOST_COMPILE ||
                  get_compiler_target().TARGET_ID == amdgcn_target_id::HOST,
              "Host compile must target HOST architecture");

// TODO: c++20 use the make functions and constexpr if to avoid string construction and find at
// runtime
#define MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID(NAME_STRING, TARGET_ID) \
    if(str.find(NAME_STRING) != std::string::npos)                                    \
    {                                                                                 \
        return amdgcn_target_id::TARGET_ID;                                           \
    }                                                                                 \
    else

/**
 * @brief Converts a lower-case string to the corresponding amdgcn_target_arch_id value.
 *        Returns amdgcn_target_arch_id::HOST if no match is found.
 *        Matches if the input contains the architecture substring.
 *        Example: "gfx908", "gfx90a", "gfx1100", etc. can be parsed from hip runtime info.
 */
// TODO: c++20 constexpr if and string_view to avoid std::string construction and find at runtime
// TODO: c++20 return amdgcn_target instance instead of just the target id
CK_TILE_HOST auto hip_device_prop_gcn_arch_name_to_amdgcn_target_id(char const* testStr)
{
    auto str = std::string(testStr);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx908", GFX908);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx90a", GFX90A);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx942", GFX942);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx950", GFX950);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1030", GFX1030);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1031", GFX1031);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1032", GFX1032);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1033", GFX1033);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1034", GFX1034);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1035", GFX1035);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1036", GFX1036);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx10_3_generic", GFX103_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1100", GFX1100);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1101", GFX1101);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1102", GFX1102);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1103", GFX1103);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1150", GFX1150);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1151", GFX1151);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1152", GFX1152);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1153", GFX1153);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx11_generic", GFX11_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1170", GFX1170);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1171", GFX1171);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx11_7_generic", GFX11_7_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1200", GFX1200);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1201", GFX1201);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx12_generic", GFX12_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1250", GFX1250);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("gfx1251", GFX1251);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID("amdgcnspirv", AMDGCN_SPIRV);

    // Default case: return HOST target if no match is found
    return amdgcn_target_id::HOST;
}

#undef MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_TARGET_ID

/**
 * @brief SFINAE enabler for a compiler target if the target id is in the list of supported target
 * ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetIds The list of supported target ids, e.g., amdgcn_target_id::GFX908
 */
template <typename CompilerTarget, amdgcn_target_id... SupportedTargetIds>
using enable_if_target_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget::TARGET_ID, SupportedTargetIds...)>;

/**
 * @brief SFINAE enabler for a compiler target if the family id is in the list of supported family
 * ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetFamilyIds The list of supported family ids, e.g.,
 * amdgcn_target_family_id::GFX9
 */
template <typename CompilerTarget, amdgcn_target_family_id... SupportedTargetFamilyIds>
using enable_if_target_family_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget::FAMILY_ID, SupportedTargetFamilyIds...)>;

/**
 * @brief SFINAE enabler for a compiler target if the arch id is in the list of supported arch ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetArchIds The list of supported arch ids, e.g., amdgcn_target_arch_id::CDNA
 */
template <typename CompilerTarget, amdgcn_target_arch_id... SupportedTargetArchIds>
using enable_if_target_arch_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget::ARCH_ID, SupportedTargetArchIds...)>;

/**
 * @brief SFINAE enabler for a compiler target if the wave size id is in the list of supported wave
 * size ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetWaveSizeIds The list of supported wave size ids, e.g.,
 * amdgcn_target_wave_size_id::WAVE64
 */
template <typename CompilerTarget, amdgcn_target_wave_size_id... SupportedTargetWaveSizeIds>
using enable_if_target_wave_size_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget::WAVE_SIZE_ID, SupportedTargetWaveSizeIds...)>;

/// Specialized enablers for common families, architectures, and wave sizes ///

/**
 * @brief SFINAE enabler for GFX9 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_family_gfx9_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX9>;

/**
 * @brief SFINAE enabler for GFX10.3 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_family_gfx10_3_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX10_3>;

/**
 * @brief SFINAE enabler for GFX11 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_family_gfx11_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX11>;

/**
 * @brief SFINAE enabler for GFX117 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_family_gfx117_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX117>;

/**
 * @brief SFINAE enabler for GFX12 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_family_gfx12_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX12>;

/**
 * @brief SFINAE enabler for GFX1250 target
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_gfx1250_t = enable_if_target_id_t<CompilerTarget, amdgcn_target_id::GFX1250>;

/**
 * @brief SFINAE enabler for GFX1251 target
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_gfx1251_t = enable_if_target_id_t<CompilerTarget, amdgcn_target_id::GFX1251>;

/**
 * @brief SFINAE enabler for CDNA architecture targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_arch_cdna_t =
    enable_if_target_arch_id_t<CompilerTarget, amdgcn_target_arch_id::CDNA>;

/**
 * @brief SFINAE enabler for RDNA architecture targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_arch_rdna_t =
    enable_if_target_arch_id_t<CompilerTarget, amdgcn_target_arch_id::RDNA>;

/**
 * @brief SFINAE enabler for WAVE32 size targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_wave32_t =
    enable_if_target_wave_size_id_t<CompilerTarget, amdgcn_target_wave_size_id::WAVE32>;

/**
 * @brief SFINAE enabler for WAVE64 size targets
 * @tparam CompilerTarget The compiler target to check
 */
template <typename CompilerTarget>
using enable_if_target_wave64_t =
    enable_if_target_wave_size_id_t<CompilerTarget, amdgcn_target_wave_size_id::WAVE64>;

#elif __cplusplus >= 202002L

struct amdgcn_target
{
    // Target architecture identifiers
    // These are set to HOST (0) by default
    // TARGET_ID is the specific architecture id (e.g., GFX908)
    // FAMILY_ID is the architecture family id (e.g., GFX9)
    // ARCH_ID is the architecture class id (e.g., CDNA, RDNA)
    // WAVE_SIZE_ID is the wavefront size id (e.g., WAVE32, WAVE64)
    const amdgcn_target_id TARGET_ID              = amdgcn_target_id::HOST;
    const amdgcn_target_family_id FAMILY_ID       = amdgcn_target_family_id::HOST;
    const amdgcn_target_arch_id ARCH_ID           = amdgcn_target_arch_id::HOST;
    const amdgcn_target_wave_size_id WAVE_SIZE_ID = amdgcn_target_wave_size_id::HOST;
};

CK_TILE_HOST_DEVICE void print(amdgcn_target const& targetObj)
{
    printf("CompilerTarget TARGET_ID                : %s\n", to_string(targetObj.TARGET_ID));
    printf("               FAMILY_ID                : %s\n", to_string(targetObj.FAMILY_ID));
    printf("               ARCH_ID                  : %s\n", to_string(targetObj.ARCH_ID));
    printf("               WAVE_SIZE_ID             : %d\n",
           static_cast<int>(targetObj.WAVE_SIZE_ID));
}

static constexpr auto make_amdgcn_gfx10_3_target(amdgcn_target_id targetId)
{
    return amdgcn_target{.TARGET_ID    = targetId,
                         .FAMILY_ID    = amdgcn_target_family_id::GFX10_3,
                         .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                         .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
}

static constexpr auto make_amdgcn_gfx9_target(amdgcn_target_id targetId)
{
    return amdgcn_target{.TARGET_ID    = targetId,
                         .FAMILY_ID    = amdgcn_target_family_id::GFX9,
                         .ARCH_ID      = amdgcn_target_arch_id::CDNA,
                         .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE64};
}

static constexpr auto make_amdgcn_gfx11_target(amdgcn_target_id targetId)
{
    return amdgcn_target{.TARGET_ID    = targetId,
                         .FAMILY_ID    = amdgcn_target_family_id::GFX11,
                         .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                         .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
}

static constexpr auto make_amdgcn_gfx117_target(amdgcn_target_id targetId)
{
    return amdgcn_target{.TARGET_ID    = targetId,
                         .FAMILY_ID    = amdgcn_target_family_id::GFX117,
                         .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                         .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
}

static constexpr auto make_amdgcn_gfx12_target(amdgcn_target_id targetId)
{
    return amdgcn_target{.TARGET_ID    = targetId,
                         .FAMILY_ID    = amdgcn_target_family_id::GFX12,
                         .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                         .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
}

static constexpr auto make_amdgcn_gfx1250_target(amdgcn_target_id targetId)
{
    return amdgcn_target{.TARGET_ID    = targetId,
                         .FAMILY_ID    = amdgcn_target_family_id::GFX1250,
                         .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                         .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
}

static constexpr auto make_amdgcn_gfx1251_target(amdgcn_target_id targetId)
{
    return amdgcn_target{.TARGET_ID    = targetId,
                         .FAMILY_ID    = amdgcn_target_family_id::GFX1251,
                         .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                         .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
}

static constexpr bool is_target_family_gfx9(amdgcn_target target)
{
    return target.FAMILY_ID == amdgcn_target_family_id::GFX9;
}

static constexpr bool is_target_family_gfx10_3(amdgcn_target target)
{
    return target.FAMILY_ID == amdgcn_target_family_id::GFX10_3;
}

static constexpr bool is_target_family_gfx11(amdgcn_target target)
{
    return target.FAMILY_ID == amdgcn_target_family_id::GFX11;
}

static constexpr bool is_target_family_gfx117(amdgcn_target target)
{
    return target.FAMILY_ID == amdgcn_target_family_id::GFX117;
}

static constexpr bool is_target_family_gfx12(amdgcn_target target)
{
    return target.FAMILY_ID == amdgcn_target_family_id::GFX12;
}

static constexpr bool is_target_family_gfx1250(amdgcn_target target)
{
    return target.FAMILY_ID == amdgcn_target_family_id::GFX1250;
}

static constexpr bool is_target_family_gfx1251(amdgcn_target target)
{
    return target.FAMILY_ID == amdgcn_target_family_id::GFX1251;
}

static constexpr bool is_target_arch_cdna(amdgcn_target target)
{
    return target.ARCH_ID == amdgcn_target_arch_id::CDNA;
}

static constexpr bool is_target_arch_rdna(amdgcn_target target)
{
    return target.ARCH_ID == amdgcn_target_arch_id::RDNA;
}

static constexpr bool is_target_wave_size_32(amdgcn_target target)
{
    return target.WAVE_SIZE_ID == amdgcn_target_wave_size_id::WAVE32;
}

static constexpr bool is_target_wave_size_64(amdgcn_target target)
{
    return target.WAVE_SIZE_ID == amdgcn_target_wave_size_id::WAVE64;
}

// Helper to map compiler state to target arch id
#define MAP_COMPILER_STATE_TO_GFX10_3_TARGET(COMPILER_STATE, TARGET_ID) \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)          \
    {                                                                   \
        return make_amdgcn_gfx9_target(amdgcn_target_id::TARGET_ID);    \
    }

#define MAP_COMPILER_STATE_TO_GFX9_TARGET(COMPILER_STATE, TARGET_ID) \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)       \
    {                                                                \
        return make_amdgcn_gfx9_target(amdgcn_target_id::TARGET_ID); \
    }

#define MAP_COMPILER_STATE_TO_GFX11_TARGET(COMPILER_STATE, TARGET_ID) \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)        \
    {                                                                 \
        return make_amdgcn_gfx11_target(amdgcn_target_id::TARGET_ID); \
    }

#define MAP_COMPILER_STATE_TO_GFX12_TARGET(COMPILER_STATE, TARGET_ID) \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)        \
    {                                                                 \
        return make_amdgcn_gfx12_target(amdgcn_target_id::TARGET_ID); \
    }

#define MAP_COMPILER_STATE_TO_GFX1250_TARGET(COMPILER_STATE, TARGET_ID) \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)          \
    {                                                                   \
        return make_amdgcn_gfx1250_target(amdgcn_target_id::TARGET_ID); \
    }

#define MAP_COMPILER_STATE_TO_GFX1251_TARGET(COMPILER_STATE, TARGET_ID) \
    if constexpr(amdgcn_compiler_target_state::COMPILER_STATE)          \
    {                                                                   \
        return make_amdgcn_gfx1251_target(amdgcn_target_id::TARGET_ID); \
    }

/*! @brief Returns the amdgcn_target of the current compiler pass.
 * @note This is where we tie the compiler state to our internal target architecture representation
 * at compile time.
 */
CK_TILE_HOST_DEVICE constexpr auto get_compiler_target()
{
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX908, GFX908);
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX90A, GFX90A);
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX942, GFX942);
    MAP_COMPILER_STATE_TO_GFX9_TARGET(CK_TILE_ARCH_GFX950, GFX950);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1030, GFX1030);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1031, GFX1031);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1032, GFX1032);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1033, GFX1033);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1034, GFX1034);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1035, GFX1035);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX1036, GFX1036);
    MAP_COMPILER_STATE_TO_GFX10_3_TARGET(CK_TILE_ARCH_GFX10_3_GENERIC, GFX103_GENERIC);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1100, GFX1100);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1101, GFX1101);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1102, GFX1102);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1103, GFX1103);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1150, GFX1150);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1151, GFX1151);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1152, GFX1152);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX1153, GFX1153);
    MAP_COMPILER_STATE_TO_GFX11_TARGET(CK_TILE_ARCH_GFX11_GENERIC, GFX11_GENERIC);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1170, GFX1170);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1171, GFX1171);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX11_7_GENERIC, GFX11_7_GENERIC);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1200, GFX1200);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX1201, GFX1201);
    MAP_COMPILER_STATE_TO_GFX12_TARGET(CK_TILE_ARCH_GFX12_GENERIC, GFX12_GENERIC);
    MAP_COMPILER_STATE_TO_GFX1250_TARGET(CK_TILE_ARCH_GFX1250, GFX1250);
    MAP_COMPILER_STATE_TO_GFX1251_TARGET(CK_TILE_ARCH_GFX1251, GFX1251);

    // Default to HOST
    return amdgcn_target{};
}

// Cleanup
#undef MAP_COMPILER_STATE_TO_GFX9_TARGET
#undef MAP_COMPILER_STATE_TO_GFX10_3_TARGET
#undef MAP_COMPILER_STATE_TO_GFX11_TARGET
#undef MAP_COMPILER_STATE_TO_GFX12_TARGET
#undef MAP_COMPILER_STATE_TO_GFX1250_TARGET
#undef MAP_COMPILER_STATE_TO_GFX1251_TARGET

// Sanity check: device compile must have a valid target architecture
static_assert(!amdgcn_compiler_target_state::CK_TILE_DEVICE_COMPILE ||
                  get_compiler_target().TARGET_ID != amdgcn_target_id::HOST,
              "Device compile must have a valid target device architecture");

// Sanity check: host compile must have HOST target architecture
static_assert(!amdgcn_compiler_target_state::CK_TILE_HOST_COMPILE ||
                  get_compiler_target().TARGET_ID == amdgcn_target_id::HOST,
              "Host compile must target HOST architecture");

#define MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX9_TARGET(NAME_STRING, TARGET_ID) \
    if constexpr(str.find(NAME_STRING) != std::string::npos)                            \
    {                                                                                   \
        return make_amdgcn_gfx9_target(amdgcn_target_id::TARGET_ID);                    \
    }                                                                                   \
    else

#define MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET(NAME_STRING, TARGET_ID) \
    if constexpr(str.find(NAME_STRING) != std::string::npos)                               \
    {                                                                                      \
        return make_amdgcn_gfx10_3_target(amdgcn_target_id::TARGET_ID);                    \
    }                                                                                      \
    else

#define MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET(NAME_STRING, TARGET_ID) \
    if constexpr(str.find(NAME_STRING) != std::string::npos)                             \
    {                                                                                    \
        return make_amdgcn_gfx11_target(amdgcn_target_id::TARGET_ID);                    \
    }                                                                                    \
    else

#define MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET(NAME_STRING, TARGET_ID) \
    if constexpr(str.find(NAME_STRING) != std::string::npos)                             \
    {                                                                                    \
        return make_amdgcn_gfx12_target(amdgcn_target_id::TARGET_ID);                    \
    }                                                                                    \
    else

#define MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX1250_TARGET(NAME_STRING, TARGET_ID) \
    if constexpr(str.find(NAME_STRING) != std::string::npos)                               \
    {                                                                                      \
        return make_amdgcn_gfx1250_target(amdgcn_target_id::TARGET_ID);                    \
    }                                                                                      \
    else

#define MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX1251_TARGET(NAME_STRING, TARGET_ID) \
    if constexpr(str.find(NAME_STRING) != std::string::npos)                               \
    {                                                                                      \
        return make_amdgcn_gfx1251_target(amdgcn_target_id::TARGET_ID);                    \
    }                                                                                      \
    else

/**
 * @brief Converts a lower-case string to the corresponding amdgcn_target_arch_id value.
 *        Returns amdgcn_target_arch_id::HOST if no match is found.
 *        Matches if the input contains the architecture substring.
 *        Example: "gfx908", "gfx90a", "gfx1100", etc. can be parsed from hip runtime info.
 */
CK_TILE_HOST auto hip_device_prop_gcn_arch_name_to_amdgcn_target(char const* testStr)
{
    auto str = std::string(testStr);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX9_TARGET("gfx908", GFX908);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX9_TARGET("gfx90a", GFX90A);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX9_TARGET("gfx942", GFX942);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX9_TARGET("gfx950", GFX950);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx1030", GFX1030);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx1031", GFX1031);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx1032", GFX1032);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx1033", GFX1033);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx1034", GFX1034);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx1035", GFX1035);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx1036", GFX1036);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET("gfx10_3_generic", GFX103_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1100", GFX1100);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1101", GFX1101);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1102", GFX1102);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1103", GFX1103);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1150", GFX1150);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1151", GFX1151);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1152", GFX1152);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx1153", GFX1153);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET("gfx11_generic", GFX11_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET("gfx1170", GFX1170);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET("gfx1171", GFX1171);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET("gfx11_7_generic", GFX11_7_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET("gfx1200", GFX1200);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET("gfx1201", GFX1201);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET("gfx12_generic", GFX12_GENERIC);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX1250_TARGET("gfx1250", GFX1250);
    MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX1251_TARGET("gfx1251", GFX1251);
    // Default case
    return amdgcn_target{};
}

#undef MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX9_TARGET
#undef MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX10_3_TARGET
#undef MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX11_TARGET
#undef MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX12_TARGET
#undef MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX1250_TARGET
#undef MAP_HIP_DEVICE_PROP_GCN_ARCH_NAME_STRING_TO_GFX1251_TARGET

/**
 * @brief SFINAE enabler for a compiler target if the target id is in the list of supported target
 * ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetIds The list of supported target ids, e.g., amdgcn_target_id::GFX908
 */
template <amdgcn_target CompilerTarget, amdgcn_target_id... SupportedTargetIds>
using enable_if_target_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget.TARGET_ID, SupportedTargetIds...)>;

/**
 * @brief SFINAE enabler for a compiler target if the family id is in the list of supported family
 * ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetFamilyIds The list of supported family ids, e.g.,
 * amdgcn_target_family_id::GFX9
 */
template <amdgcn_target CompilerTarget, amdgcn_target_family_id... SupportedTargetFamilyIds>
using enable_if_target_family_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget.FAMILY_ID, SupportedTargetFamilyIds...)>;

/**
 * @brief SFINAE enabler for a compiler target if the arch id is in the list of supported arch ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetArchIds The list of supported arch ids, e.g., amdgcn_target_arch_id::CDNA
 */
template <amdgcn_target CompilerTarget, amdgcn_target_arch_id... SupportedTargetArchIds>
using enable_if_target_arch_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget.ARCH_ID, SupportedTargetArchIds...)>;

/**
 * @brief SFINAE enabler for a compiler target if the wave size id is in the list of supported wave
 * size ids
 * @tparam CompilerTarget The compiler target to check
 * @tparam SupportedTargetWaveSizeIds The list of supported wave size ids, e.g.,
 * amdgcn_target_wave_size_id::WAVE64
 */
template <amdgcn_target CompilerTarget, amdgcn_target_wave_size_id... SupportedTargetWaveSizeIds>
using enable_if_target_wave_size_id_t =
    std::enable_if_t<is_any_value_of(CompilerTarget.WAVE_SIZE_ID, SupportedTargetWaveSizeIds...)>;

/// Specialized enablers for common families, architectures, and wave sizes ///

/**
 * @brief SFINAE enabler for GFX9 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_family_gfx9_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX9>;

/**
 * @brief SFINAE enabler for GFX10.3 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_family_gfx10_3_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX10_3>;

/**
 * @brief SFINAE enabler for GFX11 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_family_gfx11_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX11>;

/**
 * @brief SFINAE enabler for GFX117 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_family_gfx117_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX117>;

/**
 * @brief SFINAE enabler for GFX12 family targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_family_gfx12_t =
    enable_if_target_family_id_t<CompilerTarget, amdgcn_target_family_id::GFX12>;

/**
 * @brief SFINAE enabler for CDNA architecture targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_arch_cdna_t =
    enable_if_target_arch_id_t<CompilerTarget, amdgcn_target_arch_id::CDNA>;

/**
 * @brief SFINAE enabler for RDNA architecture targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_arch_rdna_t =
    enable_if_target_arch_id_t<CompilerTarget, amdgcn_target_arch_id::RDNA>;

/**
 * @brief SFINAE enabler for WAVE32 size targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_wave32_t =
    enable_if_target_wave_size_id_t<CompilerTarget, amdgcn_target_wave_size_id::WAVE32>;

/**
 * @brief SFINAE enabler for WAVE64 size targets
 * @tparam CompilerTarget The compiler target to check
 */
template <amdgcn_target CompilerTarget>
using enable_if_target_wave64_t =
    enable_if_target_wave_size_id_t<CompilerTarget, amdgcn_target_wave_size_id::WAVE64>;

#endif // __cplusplus <= 201703L

template <typename... Ts>
constexpr bool all_types_void = std::conjunction_v<std::is_same<void, Ts>...>;

template <typename... Enablers>
using enable_if_all = std::enable_if_t<all_types_void<Enablers...>>;

} // namespace core::arch

CK_TILE_HOST bool is_wave32()
{
    hipDeviceProp_t props{};
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
    {
        return false;
    }
    status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
    {
        return false;
    }
    return props.major > 9;
}

/*! @brief Returns the amdgcn_wave_size of the current compiler pass
 */
CK_TILE_HOST_DEVICE constexpr index_t get_warp_size()
{
    return static_cast<index_t>(core::arch::get_compiler_target().WAVE_SIZE_ID);
}

CK_TILE_DEVICE index_t get_grid_size() { return gridDim.x; }

CK_TILE_DEVICE index_t get_block_size() { return blockDim.x; }

// TODO: deprecate these
CK_TILE_DEVICE index_t get_thread_local_1d_id() { return threadIdx.x; }

CK_TILE_DEVICE index_t get_thread_global_1d_id() { return blockIdx.x * blockDim.x + threadIdx.x; }

CK_TILE_DEVICE index_t get_block_1d_id() { return blockIdx.x; }

// Use these instead
CK_TILE_DEVICE index_t get_lane_id() { return __lane_id(); }

template <bool ReturnSgpr = true>
CK_TILE_DEVICE index_t get_warp_id(bool_constant<ReturnSgpr> = {})
{
    const index_t warp_id = threadIdx.x / get_warp_size();
    if constexpr(ReturnSgpr)
    {
        return amd_wave_read_first_lane(warp_id);
    }
    else
    {
        return warp_id;
    }
}

CK_TILE_DEVICE index_t get_thread_id() { return threadIdx.x; }

CK_TILE_DEVICE index_t get_block_id() { return blockIdx.x; }

CK_TILE_DEVICE void block_sync_load_raw(index_t cnt = 0)
{
    // Note: this doesn't force LDS to complete.
#ifdef __gfx12__
    asm volatile("s_wait_loadcnt %0 \n"
                 "s_barrier_signal -1 \n"
                 "s_barrier_wait -1"
                 :
                 : "n"(cnt)
                 : "memory");
#else
    asm volatile("s_waitcnt vmcnt(%0) \n"
                 "s_barrier"
                 :
                 : "n"(cnt)
                 : "memory");
#endif
}

// cluster related builtins
CK_TILE_DEVICE auto get_cluster_id_x()
{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    return __builtin_amdgcn_cluster_id_x();
#else
    return 0;
#endif
}

CK_TILE_DEVICE auto get_cluster_id_y()
{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    return __builtin_amdgcn_cluster_id_y();
#else
    return 0;
#endif
}

CK_TILE_DEVICE auto get_cluster_id_z()
{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    return __builtin_amdgcn_cluster_id_z();
#else
    return 0;
#endif
}

CK_TILE_DEVICE uint32_t get_cluster_workgroup_id_x()
{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    return static_cast<uint32_t>(__builtin_amdgcn_cluster_workgroup_id_x());
#else
    return 0;
#endif
}

CK_TILE_DEVICE uint32_t get_cluster_workgroup_id_y()
{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    return static_cast<uint32_t>(__builtin_amdgcn_cluster_workgroup_id_y());
#else
    return 0;
#endif
}

CK_TILE_DEVICE uint32_t get_cluster_workgroup_id_z()
{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    return static_cast<uint32_t>(__builtin_amdgcn_cluster_workgroup_id_z());
#else
    return 0;
#endif
}

/// The largest workgroup id z in the cluster: the cluster's z size minus 1 (0 without a cluster
/// launch).
CK_TILE_DEVICE uint32_t get_cluster_workgroup_max_id_z()
{
#if CK_TILE_ENABLE_CLUSTER_LAUNCH
    return static_cast<uint32_t>(__builtin_amdgcn_cluster_workgroup_max_id_z());
#else
    return 0;
#endif
}

// Workgroup masks of a cluster_x by cluster_y cluster, as TDM's workgroup_mask takes them: bit i
// is the workgroup whose cluster flat id, x + y * cluster_x, is i.

/// The workgroups whose cluster x is x: one per row.
CK_TILE_HOST_DEVICE constexpr uint32_t
cluster_mask_same_x(index_t cluster_x, index_t cluster_y, index_t x)
{
    uint32_t column = 0;
    for(index_t y = 0; y < cluster_y; ++y)
        column |= 1u << (y * cluster_x);
    return column << x;
}

/// The workgroups whose cluster y is y: a whole row.
CK_TILE_HOST_DEVICE constexpr uint32_t cluster_mask_same_y(index_t cluster_x, index_t y)
{
    return ((1u << cluster_x) - 1u) << (y * cluster_x);
}

// https://llvm.org/docs/AMDGPU/gfx9_waitcnt.html
struct WaitcntLayoutGfx12
{ // s_wait_loadcnt_dscnt: mem[13:8], ds[5:0]
    CK_TILE_DEVICE static constexpr index_t VM_MASK   = 0x3F; // mem
    CK_TILE_DEVICE static constexpr index_t LGKM_MASK = 0x3F; // ds
    CK_TILE_DEVICE static constexpr bool HAS_EXP      = false;

    CK_TILE_DEVICE static constexpr index_t pack_vm(index_t c) { return ((c & VM_MASK) << 8); }
    CK_TILE_DEVICE static constexpr index_t pack_lgkm(index_t c) { return ((c & LGKM_MASK) << 0); }
    CK_TILE_DEVICE static constexpr index_t pack_exp(index_t) { return 0; }
};

struct WaitcntLayoutGfx11
{ // vm[15:10] (6), lgkm[9:4] (6), exp [2:0] (3)
    CK_TILE_DEVICE static constexpr index_t VM_MASK   = 0x3F;
    CK_TILE_DEVICE static constexpr index_t LGKM_MASK = 0x3F;
    CK_TILE_DEVICE static constexpr index_t EXP_MASK  = 0x07;
    CK_TILE_DEVICE static constexpr bool HAS_EXP      = true;

    CK_TILE_DEVICE static constexpr index_t pack_vm(index_t c) { return ((c & VM_MASK) << 10); }
    CK_TILE_DEVICE static constexpr index_t pack_lgkm(index_t c) { return ((c & LGKM_MASK) << 4); }
    CK_TILE_DEVICE static constexpr index_t pack_exp(index_t c) { return (c & EXP_MASK); }
};

struct WaitcntLayoutLegacy
{ // FE'DC'BA98'7'654'3210 => VV'UU'LLLL'U'EEE'VVVV
    CK_TILE_DEVICE static constexpr index_t VM_MASK   = 0x3F; // split: low4 + hi2
    CK_TILE_DEVICE static constexpr index_t LGKM_MASK = 0x0F; // [11:8]
    CK_TILE_DEVICE static constexpr index_t EXP_MASK  = 0x07; // [6:4]
    CK_TILE_DEVICE static constexpr bool HAS_EXP      = true;

    CK_TILE_DEVICE static constexpr index_t pack_vm(index_t c)
    {
        c &= VM_MASK;
        return ((c & 0xF) << 0) | ((c & 0x30) << 10);
    }
    CK_TILE_DEVICE static constexpr index_t pack_lgkm(index_t c) { return ((c & LGKM_MASK) << 8); }
    CK_TILE_DEVICE static constexpr index_t pack_exp(index_t c) { return ((c & EXP_MASK) << 4); }
};

// Select active layout
#if defined(__gfx12__)
using Waitcnt = WaitcntLayoutGfx12;
#elif defined(__gfx11__) || defined(__gfx117__)
using Waitcnt = WaitcntLayoutGfx11;
#else
using Waitcnt = WaitcntLayoutLegacy;
#endif

//----------------------------------------------
// Public API: only from_* (constexpr templates)
//----------------------------------------------
struct waitcnt_arg
{
    // kMax* exposed for callers; match field widths per-arch
#if defined(__gfx12__)
    CK_TILE_DEVICE static constexpr index_t kMaxVmCnt   = 0x3F; // 6 bits
    CK_TILE_DEVICE static constexpr index_t kMaxLgkmCnt = 0x3F; // 6 bits
    CK_TILE_DEVICE static constexpr index_t kMaxExpCnt  = 0x0;  // none
#elif defined(__gfx11__) || defined(__gfx117__)
    CK_TILE_DEVICE static constexpr index_t kMaxVmCnt   = 0x3F; // 6 bits
    CK_TILE_DEVICE static constexpr index_t kMaxLgkmCnt = 0x3F; // 6 bits
    CK_TILE_DEVICE static constexpr index_t kMaxExpCnt  = 0x07; // 3 bits
#else
    CK_TILE_DEVICE static constexpr index_t kMaxVmCnt   = 0x3F; // 6 bits (split)
    CK_TILE_DEVICE static constexpr index_t kMaxLgkmCnt = 0x0F; // 4 bits
    CK_TILE_DEVICE static constexpr index_t kMaxExpCnt  = 0x07; // 3 bits
#endif

    template <index_t cnt>
    CK_TILE_DEVICE static constexpr index_t from_vmcnt()
    {
        static_assert((cnt & ~Waitcnt::VM_MASK) == 0, "vmcnt out of range");
        return Waitcnt::pack_vm(cnt);
    }

    template <index_t cnt>
    CK_TILE_DEVICE static constexpr index_t from_lgkmcnt()
    {
        static_assert((cnt & ~Waitcnt::LGKM_MASK) == 0, "lgkmcnt out of range");
        return Waitcnt::pack_lgkm(cnt);
    }

    template <index_t cnt>
    CK_TILE_DEVICE static constexpr index_t from_expcnt()
    {
        if constexpr(Waitcnt::HAS_EXP)
        {
            // EXP_MASK only exists on pre-gfx12
#if !defined(__gfx12__)
            static_assert((cnt & ~Waitcnt::EXP_MASK) == 0, "expcnt out of range");
            return Waitcnt::pack_exp(cnt);
#else
            (void)cnt;
            return 0;
#endif
        }
        else
        {
            static_assert(cnt == 0, "expcnt unsupported on this arch");
            return 0;
        }
    }
};

#if defined(__gfx12__)
extern "C" CK_TILE_DEVICE_EXTERN void
llvm_amdgcn_s_wait_dscnt(unsigned short count) asm("llvm.amdgcn.s.wait.dscnt");

extern "C" CK_TILE_DEVICE_EXTERN void
llvm_amdgcn_s_wait_loadcnt(unsigned short count) asm("llvm.amdgcn.s.wait.loadcnt");
#endif

template <index_t vmcnt   = waitcnt_arg::kMaxVmCnt,
          index_t expcnt  = waitcnt_arg::kMaxExpCnt,
          index_t lgkmcnt = waitcnt_arg::kMaxLgkmCnt>
CK_TILE_DEVICE void s_waitcnt()
{
#if defined(__gfx12__)
    // GFX12 do't use __builtin_amdgcn_s_waitcnt
    if constexpr(lgkmcnt != waitcnt_arg::kMaxLgkmCnt)
    {
        constexpr index_t dscnt_val = waitcnt_arg::from_lgkmcnt<lgkmcnt>();
        llvm_amdgcn_s_wait_dscnt(dscnt_val);
    }
    if constexpr(vmcnt != waitcnt_arg::kMaxVmCnt)
    {
        constexpr index_t loadcnt_val = waitcnt_arg::from_vmcnt<vmcnt>();
        llvm_amdgcn_s_wait_loadcnt(loadcnt_val);
    }
#else
    __builtin_amdgcn_s_waitcnt(waitcnt_arg::from_vmcnt<vmcnt>() |
                               waitcnt_arg::from_expcnt<expcnt>() |
                               waitcnt_arg::from_lgkmcnt<lgkmcnt>());
#endif
}
template <index_t lgkmcnt = waitcnt_arg::kMaxLgkmCnt>
CK_TILE_DEVICE void s_waitcnt_lgkm()
{
    s_waitcnt<waitcnt_arg::kMaxVmCnt, waitcnt_arg::kMaxExpCnt, lgkmcnt>();
}

template <index_t N = 0>
CK_TILE_DEVICE void s_wait_dscnt()
{
#if defined(__gfx12__)
    constexpr index_t dscnt_val = waitcnt_arg::from_lgkmcnt<N>();
    llvm_amdgcn_s_wait_dscnt(dscnt_val);
#else
    __builtin_amdgcn_s_waitcnt(waitcnt_arg::from_lgkmcnt<N>());
#endif
}

/// s_wait_dscnt N exactly where it is written. LLVM's waitcnt pass may drop or relax the
/// intrinsic in s_wait_dscnt when its own analysis needs no wait there, so a pipeline that paces
/// its LDS reads ahead of their use loses the waits it placed.
template <index_t N = 0>
CK_TILE_DEVICE void s_wait_dscnt_pinned()
{
#if defined(__gfx12__)
    static_assert(N >= 0 && N <= waitcnt_arg::kMaxLgkmCnt, "dscnt out of range");
    asm volatile("s_wait_dscnt %0" ::"n"(N) : "memory");
#else
    s_wait_dscnt<N>();
#endif
}

#if CK_TILE_HAS_ASYNCMARK
namespace detail {
// Some compilers take a trailing stage mask operand in the asyncmark builtins. MaskType holds its
// type for those and is empty otherwise, which drops the mask: such compilers keep one sequence
// of marks for all stages, so after each wait at least the async operations that the stage mask
// asks for have completed.
template <typename... MaskType>
struct asyncmark_builtins
{
    template <unsigned int StageMask>
    CK_TILE_DEVICE static void mark()
    {
        __builtin_amdgcn_asyncmark(MaskType{StageMask}...);
    }

    template <index_t NumMarks, unsigned int StageMask>
    CK_TILE_DEVICE static void wait()
    {
        __builtin_amdgcn_wait_asyncmark(NumMarks, MaskType{StageMask}...);
    }
};

// Overload resolution selects the arity the builtins accept. The probe sits in a function
// template's return type because clang checks AMDGPU builtin calls against an enclosing function,
// which partial specializations and default template arguments lack.
template <typename StageMask>
auto select_asyncmark_builtins(int) -> decltype(__builtin_amdgcn_asyncmark(StageMask{}),
                                                asyncmark_builtins<StageMask>{});

template <typename StageMask>
asyncmark_builtins<> select_asyncmark_builtins(long);

using asyncmark_builtins_t = decltype(select_asyncmark_builtins<unsigned int>(0));
} // namespace detail

// Appends an asyncmark to the sequence of each stage in StageMask, a mask of LLVM's async stage
// bits in which zero names every stage.
template <unsigned int StageMask = 0>
CK_TILE_DEVICE void asyncmark()
{
    detail::asyncmark_builtins_t::template mark<StageMask>();
}

// Waits until the sequence of each stage in StageMask, where zero names every stage, holds at
// most NumMarks asyncmarks.
template <index_t NumMarks = 0, unsigned int StageMask = 0>
CK_TILE_DEVICE void wait_asyncmark()
{
    detail::asyncmark_builtins_t::template wait<NumMarks, StageMask>();
}
#endif

namespace detail {
// gfx1250 issues the async global->LDS loads with inline asm by default
// (CK_TILE_USE_AMD_LDS_DIRECT_LOAD_INLINE_ASM). The compiler's asyncmark tracking cannot see
// inline asm, so wait_asyncmark() emits no wait for those loads and LDS could be read before
// they land. Wait on the hardware counter as well. N counts instructions here and marks in
// wait_asyncmark(); every mark covers at least one instruction, so this wait is never looser.
// Once the loads are compiler builtins on gfx1250 (the macro 0 or removed), this emits nothing
// and can be deleted.
template <index_t N>
CK_TILE_DEVICE void wait_inline_asm_async_loads()
{
#if defined(__gfx125__) && defined(CK_TILE_USE_AMD_LDS_DIRECT_LOAD_INLINE_ASM) && \
    CK_TILE_USE_AMD_LDS_DIRECT_LOAD_INLINE_ASM
    __builtin_amdgcn_s_wait_asynccnt(N);
#endif
}
} // namespace detail

template <index_t N = 0>
CK_TILE_DEVICE void s_wait_asynccnt()
{
#if CK_TILE_HAS_ASYNCMARK
    // CK's async load paths (buffer_view, tile_scatter_gather) asyncmark the DMAs they issue, so
    // for those this has the same effect on gfx12+. Inline-asm DMAs carry no asyncmark and are not
    // waited for here: see amd_async_global_store_from_lds_wait().
    wait_asyncmark<N>();
    detail::wait_inline_asm_async_loads<N>();
#elif defined(__gfx125__)
    __builtin_amdgcn_s_wait_asynccnt(N);
#else
    (void)N;
#endif
}

// Waits on the ASYNCcnt hardware counter itself, for async loads the compiler cannot track (inline
// asm, or loads without an asyncmark). Emits nothing when the compiler has no s_wait_asynccnt
// builtin for the target: targets without the counter, and compilers that predate it (ROCm 7.0).
template <index_t N = 0>
CK_TILE_DEVICE void s_wait_asynccnt_hw()
{
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_s_wait_asynccnt)
    __builtin_amdgcn_s_wait_asynccnt(N);
#else
    (void)N;
#endif
}

template <index_t vmcnt   = waitcnt_arg::kMaxVmCnt,
          index_t expcnt  = waitcnt_arg::kMaxExpCnt,
          index_t lgkmcnt = waitcnt_arg::kMaxLgkmCnt>
CK_TILE_DEVICE void s_waitcnt_barrier()
{
#if defined(__gfx12__)
    // GFX12 optimization: Manual barrier implementation avoids performance penalty
    // from __builtin_amdgcn_s_barrier which inserts extra s_wait_loadcnt_dscnt 0x0
    if constexpr(lgkmcnt != waitcnt_arg::kMaxLgkmCnt)
    {
        constexpr index_t dscnt_val = waitcnt_arg::from_lgkmcnt<lgkmcnt>();
        llvm_amdgcn_s_wait_dscnt(dscnt_val);
    }
    if constexpr(vmcnt != waitcnt_arg::kMaxVmCnt)
    {
        constexpr index_t loadcnt_val = waitcnt_arg::from_vmcnt<vmcnt>();
        llvm_amdgcn_s_wait_loadcnt(loadcnt_val);
    }
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
#else
    s_waitcnt<vmcnt, expcnt, lgkmcnt>();
    __builtin_amdgcn_s_barrier();
#endif
}

template <index_t lgkmcnt = 0>
CK_TILE_DEVICE void block_sync_lds()
{
    if constexpr(lgkmcnt != 0)
    {
        // Partial or no LDS wait: the caller keeps ds_loads in flight across the barrier. A
        // workgroup fence would drain them (s_wait_dscnt 0), so use the unfenced barrier.
        s_waitcnt_barrier<waitcnt_arg::kMaxVmCnt, waitcnt_arg::kMaxExpCnt, lgkmcnt>();
    }
    else
    {
        // LDS fence: synchronize LDS across a workgroup barrier. The release/acquire fences make
        // the barrier visible to the LLVM memory model so the optimizer cannot move LDS accesses
        // across it; "local" keeps them LDS-only (no VMEM synchronization is added). The explicit
        // lgkmcnt/dscnt wait is kept as a workaround for ROCm 7.2-10.1 where a release fence's
        // wait could be elided when it was the first memory op in a loop (loop-carried counts
        // mishandled); see ac4f0dc9 / ck::block_sync_lds.
        s_waitcnt_lgkm<lgkmcnt>();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
#if defined(__gfx12__)
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
#else
        __builtin_amdgcn_s_barrier();
#endif
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
}

// Until at most kInFlight vector ALU instructions are unfinished, WMMAs included. WMMAs, exp2 and
// the like, and other instructions finish out of order: with kInFlight > 0 only what has that many
// later instructions of its kind, or WMMAs, is sure to be done.
//
// For kernels built in the expert scheduling mode (-mllvm -amdgpu-expert-scheduling-mode), where
// the hardware does not keep a load from writing a register that an earlier vector ALU instruction
// has yet to read. Clang before 24 does not insert that wait: such a kernel has to call this ahead
// of its LDS and memory loads, or gets wrong results now and then.
template <index_t kInFlight = 0>
CK_TILE_DEVICE void wait_valu()
{
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__)
    static_assert(0 <= kInFlight && kInFlight < 16);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_wait_alu depctr_va_vdst(%0)" ::"n"(kInFlight) : "memory");
    __builtin_amdgcn_sched_barrier(0);
#endif
}

namespace detail {
// Opaque to the compiler: what makes x stays ahead of this, and what uses it behind.
// x has to be in one of the first 256 VGPRs for it, of which many at a time make others spill.
template <typename T>
CK_TILE_DEVICE void pin_in_vgprs([[maybe_unused]] T& x)
{
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(x));
#endif
}
} // namespace detail

// Ahead of the first use of the results of transcendental instructions (exp, log, rcp, ...), in all
// kernels for gfx1250: an instruction that reads such a result can get the old value of the
// register, however far behind it comes, unless va_vdst(0) is in between. Clang inserts that wait
// from llvm/llvm-project#252731 on. It waits for the WMMAs in flight too: best once for many, of
// which an array can be pinned one by one ahead of this (detail::pin_in_vgprs).
template <typename... Ts>
CK_TILE_DEVICE void wait_trans_results([[maybe_unused]] Ts&... results)
{
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
    (detail::pin_in_vgprs(results), ...);
    asm volatile("s_wait_alu depctr_va_vdst(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// Divides by a run-time number that is the same for all lanes, 0 < divisor < 2^31. What compilers
// make of a division uses v_rcp, whose result they do not wait for, see wait_trans_results. The
// dividends, not negative either, can differ between the lanes.
struct UniformDivisor
{
    uint32_t divisor;
    uint32_t inverse; // 2^32 / divisor, a little less

    CK_TILE_DEVICE explicit UniformDivisor(int32_t divisor_)
        : divisor(static_cast<uint32_t>(divisor_)), inverse(0)
    {
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__)
        // opaque: else the compiler keeps the rcp of a divisor in a VGPR from one use to the next
        uint32_t d = divisor;
        asm volatile("" : "+s"(d));
        float rcp = __builtin_amdgcn_rcpf(static_cast<float>(d));
        wait_trans_results(rcp);
        // a few steps below 2^32: the estimate must not be too large, whatever the rcp rounds to
        const uint32_t estimate = __builtin_amdgcn_readfirstlane(
            static_cast<uint32_t>(rcp * bit_cast<float>(uint32_t{0x4f7ffffa})));
        inverse = estimate + MulHi(estimate, 0u - divisor * estimate);
#endif
    }
    CK_TILE_DEVICE int32_t Quotient(int32_t dividend) const
    {
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__)
        const uint32_t n = static_cast<uint32_t>(dividend);
        uint32_t q       = MulHi(n, inverse);
        // up to two too small
        q += n - q * divisor >= divisor ? 1 : 0;
        q += n - q * divisor >= divisor ? 1 : 0;
        return static_cast<int32_t>(q);
#else
        return dividend / static_cast<int32_t>(divisor);
#endif
    }
    CK_TILE_DEVICE int32_t Remainder(int32_t dividend) const
    {
        return dividend - Quotient(dividend) * static_cast<int32_t>(divisor);
    }

    private:
    CK_TILE_DEVICE static uint32_t MulHi(uint32_t a, uint32_t b)
    {
        return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32);
    }
};

// Until the LDS and memory instructions issued so far have read their registers. For the same
// kernels as wait_valu, behind stores whose registers are written soon: clang before 24 can drop
// the wait it needs there.
CK_TILE_DEVICE void wait_vmem_sources()
{
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_wait_alu depctr_vm_vsrc(0)" ::: "memory");
#endif
}

// gfx1250: pushes the LDS writes that are still queued to the LDS banks, those of every wave
// that shares the LDS (ended ones too), so the wave that issues a copy can flush for all of them.
// s_wait_dscnt 0 can return while a DS store still waits in the write queue, and a tensor or
// asynchronous copy does not wait for that queue: it would read the bytes from before the store,
// or have its own write overwritten by it. Six lanes OR 0 into one dword (lds_ptr: any LDS
// address of the workgroup, the contents stay) and the wait then completes the queued writes.
// Call it ahead of a wave's first tensor or asynchronous copy (the LDS can arrive with writes
// of its last owner still queued), ahead of one into or out of LDS that was written since (by a
// DS store or by a transfer that was waited for), and ahead of the end of a kernel that wrote
// to LDS.
// Only where lanes 0 to 5 of the wave are active (no divergent control flow, a workgroup of
// whole waves): the address and the zero are set up under the caller's EXEC.
#ifndef CK_TILE_GFX125_LDS_FLUSH
#define CK_TILE_GFX125_LDS_FLUSH 1
#endif
CK_TILE_DEVICE void lds_flush([[maybe_unused]] const void* lds_ptr)
{
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__) && CK_TILE_GFX125_LDS_FLUSH
    // Materialize the DS address/zero VGPRs inside the asm block rather than as C++ "v"(0)
    // inputs. Under AMD Clang 24.0.0git (ROCm 10.2), MachineCSE + RegisterCoalescer merges an
    // epilogue V_MOV_B32 0 with an entry-block scalar 0 coalesced into sub0 of a
    // non-rematerializable VReg_256 WMMA zero accumulator (repro: qr_tdm_sched
    // fmha_fwd_d128_bf16_group_b128x128 with lds_flush(o_lds)), extending all 8 VGPRs across
    // the mainloop and spilling 8 VGPRs. Revert to C++ "v" inputs once AMDGPU avoids
    // coalescing rematerializable immediate moves across loops into non-rematerializable
    // REG_SEQUENCE tuples.
    const uint32_t address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds_ptr));
    uint32_t exec_saved;
    uint32_t vaddr;
    uint32_t vzero;
    asm volatile("v_mov_b32 %1, %3\n"
                 "v_mov_b32 %2, 0\n"
                 "s_wait_alu depctr_va_vdst(0)\n"
                 "s_mov_b32 %0, exec_lo\n"
                 "s_mov_b32 exec_lo, 0x3f\n"
                 "ds_or_b32 %1, %2\n"
                 "s_mov_b32 exec_lo, %0\n"
                 "s_wait_dscnt 0x0"
                 : "=&s"(exec_saved), "=&v"(vaddr), "=&v"(vzero)
                 : "ri"(address)
                 : "memory");
#endif
}

// The flush in two halves: LDS writes that had completed at lds_flush_begin are in the LDS banks
// past lds_flush_end. DS stores in between are not flushed: they must not go where a transfer that
// follows reads or writes.
CK_TILE_DEVICE void lds_flush_begin([[maybe_unused]] const void* lds_ptr)
{
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__) && CK_TILE_GFX125_LDS_FLUSH
    // the registers are set up as in lds_flush, for the reason given there
    const uint32_t address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds_ptr));
    uint32_t exec_saved;
    uint32_t vaddr;
    uint32_t vzero;
    asm volatile("v_mov_b32 %1, %3\n"
                 "v_mov_b32 %2, 0\n"
                 "s_wait_alu depctr_va_vdst(0)\n"
                 "s_mov_b32 %0, exec_lo\n"
                 "s_mov_b32 exec_lo, 0x3f\n"
                 "ds_or_b32 %1, %2\n"
                 "s_mov_b32 exec_lo, %0\n"
                 "s_wait_alu depctr_vm_vsrc(0)"
                 : "=&s"(exec_saved), "=&v"(vaddr), "=&v"(vzero)
                 : "ri"(address)
                 : "memory");
#endif
}

CK_TILE_DEVICE void lds_flush_end()
{
#if defined(__gfx125__) && defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#endif
}

// Pre-asyncmark gfx9 FALLBACK for publishing direct/async global->LDS data across a barrier. The
// explicit vmcnt(0) is load-bearing -- a workgroup-scope fence does not emit a vmem wait (verified
// in ISA) -- and the "global" fence stops the optimizer from moving the VMEM loads across the
// barrier; block_sync_lds() then does the LDS-side wait + "local" fence + barrier. Prefer
// block_sync_lds_async_load() below; do not call directly from pipelines.
template <index_t vmcnt = 0>
CK_TILE_DEVICE void block_sync_lds_after_global_load()
{
    s_waitcnt<vmcnt, waitcnt_arg::kMaxExpCnt, waitcnt_arg::kMaxLgkmCnt>();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
    block_sync_lds();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "global");
}

// Completes the outstanding asynchronous global->LDS DMA loads (down to `vmcnt` still in flight)
// and publishes the LDS to the workgroup with a barrier. On the asyncmark path this is arch-
// agnostic: wait_asyncmark(vmcnt) drains the async loads and is visible to the LLVM memory model
// (no manual fence), then block_sync_lds() barriers. Otherwise it falls back per arch (gfx125
// asynccnt, gfx9 via block_sync_lds_after_global_load). Pipelines should call this rather than
// block_sync_lds_after_global_load() directly.
template <index_t vmcnt = 0>
CK_TILE_DEVICE void block_sync_lds_async_load()
{
#if CK_TILE_HAS_ASYNCMARK
    wait_asyncmark<vmcnt>();
    detail::wait_inline_asm_async_loads<vmcnt>();
    block_sync_lds();
#elif defined(__gfx125__)
    __builtin_amdgcn_s_wait_asynccnt(vmcnt);
    block_sync_lds();
#else
    block_sync_lds_after_global_load<vmcnt>();
#endif
}

template <index_t tensorcnt = 0>
CK_TILE_DEVICE void s_wait_tensorcnt()
{
#if CK_TILE_ENABLE_TDM_FEATURE
    __builtin_amdgcn_s_wait_tensorcnt(tensorcnt);
#endif
}

template <index_t tensorcnt = 0, index_t lgkmcnt = waitcnt_arg::kMaxLgkmCnt>
CK_TILE_DEVICE void s_wait_tensorcnt_barrier()
{
    s_wait_tensorcnt<tensorcnt>();
    block_sync_lds<lgkmcnt>();
}

/// The workgroup barrier alone. Unlike block_sync_lds it waits for nothing: the caller issues
/// the waits it needs first.
CK_TILE_DEVICE void s_barrier() { __builtin_amdgcn_s_barrier(); }

/// A compiler-only memory fence: no memory operation is moved across it. Emits no instruction.
CK_TILE_DEVICE void compiler_memory_fence() { asm volatile("" ::: "memory"); }

template <index_t vmcnt = 0>
CK_TILE_DEVICE void block_sync_lds_direct_load()
{
    // Publishes direct-to-LDS loaded data to a workgroup, keeping a partial `vmcnt`
    // worth of async loads in flight (the partial count must be preserved).
#if CK_TILE_HAS_ASYNCMARK
    // The loads were issued as async-form DMAs with an asyncmark() each; wait_asyncmark(vmcnt)
    // drains to `vmcnt` outstanding (memory-model-visible, no manual fence) and block_sync_lds()
    // supplies the LDS "local" fence + barrier.
    s_wait_asynccnt<vmcnt>();
    block_sync_lds();
#elif defined(__gfx125__)
    __builtin_amdgcn_s_wait_asynccnt(vmcnt);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    s_waitcnt<vmcnt, waitcnt_arg::kMaxExpCnt, waitcnt_arg::kMaxLgkmCnt>();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

CK_TILE_DEVICE void s_nop(index_t cnt = 0)
{
#if 1
    asm volatile("s_nop %0" : : "n"(cnt) :);
#else
    __builtin_amdgcn_sched_barrier(cnt);
#endif
}

#define CK_TILE_CONSTANT_ADDRESS_SPACE \
    __attribute__((address_space(      \
        static_cast<safe_underlying_type_t<address_space_enum>>(address_space_enum::constant))))

template <typename T>
__device__ T* cast_pointer_to_generic_address_space(T CK_TILE_CONSTANT_ADDRESS_SPACE* p)
{
    // cast a pointer in "Constant" address space (4) to "Generic" address space (0)
    // only c-style pointer cast seems be able to be compiled
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#endif
    return (T*)(p); // NOLINT(old-style-cast)
#ifdef __clang__
#pragma clang diagnostic pop
#endif
}

template <typename T>
__host__ __device__ T CK_TILE_CONSTANT_ADDRESS_SPACE* cast_pointer_to_constant_address_space(T* p)
{
    // cast a pointer in "Generic" address space (0) to "Constant" address space (4)
    // only c-style pointer cast seems be able to be compiled;
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
#endif
    return (T CK_TILE_CONSTANT_ADDRESS_SPACE*)p; // NOLINT(old-style-cast)
#ifdef __clang__
#pragma clang diagnostic pop
#endif
}

CK_TILE_HOST_DEVICE constexpr index_t get_smem_capacity()
{
#if defined(__gfx950__)
    return 163840;
#else
    return 65536;
#endif
}

/// Helper function to convert address space enum to string
CK_TILE_HOST_DEVICE constexpr const char* address_space_to_string(address_space_enum addr_space)
{
    switch(addr_space)
    {
    case address_space_enum::generic: return "generic";
    case address_space_enum::global: return "global";
    case address_space_enum::lds: return "lds";
    case address_space_enum::sgpr: return "sgpr";
    case address_space_enum::constant: return "constant";
    case address_space_enum::vgpr: return "vgpr";
    default: return "unknown";
    }
}

// Architecture tags
struct gfx9_t
{
};
struct gfx950_t
{
};
struct gfx103_t
{
};
struct gfx11_t
{
};
struct gfx115_t
{
};
struct gfx117_t
{
};
struct gfx12_t
{
};
struct gfx120_t
{
};
struct gfx125_t
{
};
struct gfx_invalid_t
{
};

CK_TILE_DEVICE static constexpr auto get_device_arch()
{
// FIXME(0): on all devices except gfx11 it returns gfx12_t
// FIXME(1): during the host compilation pass it returns gfx12_t
#if defined(__gfx103__)
    return gfx103_t{};
#elif defined(__gfx11__)
    return gfx11_t{};
#elif defined(__gfx117__)
    return gfx117_t{};
#elif defined(__gfx125__)
    return gfx125_t{};
#elif defined(__gfx950__)
    return gfx950_t{};
#elif defined(__gfx9__)
    return gfx9_t{};
#else
    return gfx120_t{};
#endif
}

CK_TILE_DEVICE static constexpr auto get_n_dwords_per_128b() { return 4; }

namespace detail {
CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx9_t) { return 32; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx103_t) { return 32; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx11_t) { return 32; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx115_t) { return 32; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx117_t) { return 32; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx120_t) { return 32; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx125_t) { return 64; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx950_t) { return 64; }

CK_TILE_DEVICE static constexpr auto get_n_lds_banks(gfx_invalid_t) { return 0; }

// the below is for vgpr count per arch
CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx9_t) { return 512; }

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx103_t) { return 256; }

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx11_t) { return 256; }

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx117_t) { return 256; }

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx120_t) { return 256; }

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx125_t) { return 1024; }

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx950_t) { return 512; }

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count(gfx_invalid_t) { return 0; }

// the below is for lds size per arch
CK_TILE_DEVICE static constexpr auto get_lds_size(gfx9_t) { return 64 * 1024; }

CK_TILE_DEVICE static constexpr auto get_lds_size(gfx103_t) { return 64 * 1024; }

CK_TILE_DEVICE static constexpr auto get_lds_size(gfx11_t) { return 64 * 1024; }

CK_TILE_DEVICE static constexpr auto get_lds_size(gfx117_t) { return 64 * 1024; }

CK_TILE_DEVICE static constexpr auto get_lds_size(gfx120_t) { return 64 * 1024; }

CK_TILE_DEVICE static constexpr auto get_lds_size(gfx125_t) { return 320 * 1024; }

CK_TILE_DEVICE static constexpr auto get_lds_size(gfx950_t) { return 160 * 1024; }

CK_TILE_DEVICE static constexpr auto get_lds_size(gfx_invalid_t) { return 0; }

} // namespace detail
CK_TILE_DEVICE static constexpr auto get_n_lds_banks()
{
    return detail::get_n_lds_banks(get_device_arch());
}

enum LLVMSchedGroupMask : int32_t
{
    NONE       = 0,
    ALU        = 1 << 0,
    VALU       = 1 << 1,
    SALU       = 1 << 2,
    MFMA       = 1 << 3,
    VMEM       = 1 << 4,
    VMEM_READ  = 1 << 5,
    VMEM_WRITE = 1 << 6,
    DS         = 1 << 7,
    DS_READ    = 1 << 8,
    DS_WRITE   = 1 << 9,
    TRANS      = 1 << 10,
    ALL        = (TRANS << 1) - 1,
};

/// compiler_memory_fence plus a sched_barrier: only the instruction groups in Mask (an
/// LLVMSchedGroupMask) may be scheduled across this point.
template <int32_t Mask = LLVMSchedGroupMask::NONE>
CK_TILE_DEVICE void sched_fence()
{
    compiler_memory_fence();
    __builtin_amdgcn_sched_barrier(Mask);
}

CK_TILE_DEVICE static constexpr auto get_max_vgpr_count()
{
    return detail::get_max_vgpr_count(get_device_arch());
}

CK_TILE_DEVICE static constexpr auto get_lds_size()
{
    return detail::get_lds_size(get_device_arch());
}

CK_TILE_HOST_DEVICE static constexpr auto get_max_mem_vec_inst_width()
{
    // Currently on all arch max memory vector instruction width is 16 bytes.
    return 16;
}

} // namespace ck_tile
