// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include "ck_tile/core/arch/arch.hpp"
#include "ck_tile/host/hip_check_error.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

using namespace ck_tile;
using namespace ck_tile::core::arch;

// Test address_space_enum string conversion
TEST(TestArch, AddressSpaceToString)
{
    EXPECT_STREQ(address_space_to_string(address_space_enum::generic), "generic");
    EXPECT_STREQ(address_space_to_string(address_space_enum::global), "global");
    EXPECT_STREQ(address_space_to_string(address_space_enum::lds), "lds");
    EXPECT_STREQ(address_space_to_string(address_space_enum::sgpr), "sgpr");
    EXPECT_STREQ(address_space_to_string(address_space_enum::constant), "constant");
    EXPECT_STREQ(address_space_to_string(address_space_enum::vgpr), "vgpr");
    EXPECT_STREQ(address_space_to_string(static_cast<address_space_enum>(999)), "unknown");
}

#if 1 // __cplusplus <= 201703L

// Tests make_amdgcn_gf9_target function
TEST(ArchTest, MakeGfx9TargetFields)
{
    constexpr auto target = make_amdgcn_gfx9_target<amdgcn_target_id::GFX908>();
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::GFX908);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::GFX9);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::CDNA);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::WAVE64);
}

// Tests make_amdgcn_gfx11_target function
TEST(ArchTest, MakeGfx11TargetFields)
{
    constexpr auto target = make_amdgcn_gfx11_target<amdgcn_target_id::GFX1100>();
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::GFX1100);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::GFX11);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::RDNA);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::WAVE32);
}

// Tests make_amdgcn_gfx12_target function
TEST(ArchTest, MakeGfx12TargetFields)
{
    constexpr auto target = make_amdgcn_gfx12_target<amdgcn_target_id::GFX1200>();
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::GFX1200);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::GFX12);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::RDNA);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::WAVE32);
}

// Tests default amdgcn_target
TEST(ArchTest, DefaultTargetIsHost)
{
    constexpr auto target = amdgcn_target<>{};
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::HOST);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::HOST);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::HOST);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::HOST);
}

// Tests get_compiler_target function on host
TEST(ArchTest, GetCompilerTargetDefaultIsHost)
{
    // By default, get_compiler_target should return HOST arch id because we aren't on device
    auto target = get_compiler_target();
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::HOST);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::HOST);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::HOST);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::HOST);
}

// SFINAE test setup for incoming acceptable target architecture ids
template <typename Target, typename = void>
struct SFINAETestTargetIdGfx908OrGfx90a
{
    static constexpr bool value = false;
};

// Acceptable target arch ids: GFX908, GFX90A
template <typename Target>
struct SFINAETestTargetIdGfx908OrGfx90a<
    Target,
    enable_if_target_id_t<Target, amdgcn_target_id::GFX908, amdgcn_target_id::GFX90A>>
{
    static constexpr bool value = true;
};

// SFINAE test setup for incoming acceptable target family ids
template <typename Target, typename = void>
struct SFINAETestFamilyIdGfx9
{
    static constexpr bool value = false;
};

// Acceptable target arch family ids: GFX9
template <typename Target>
struct SFINAETestFamilyIdGfx9<Target,
                              enable_if_target_family_id_t<Target, amdgcn_target_family_id::GFX9>>
{
    static constexpr bool value = true;
};

// SFINAE test setup for incoming acceptable target architecture ids
template <typename Target, typename = void>
struct SFINAETestArchIdCdna
{
    static constexpr bool value = false;
};

// Acceptable target arch ids: CDNA
template <typename Target>
struct SFINAETestArchIdCdna<Target, enable_if_target_arch_id_t<Target, amdgcn_target_arch_id::CDNA>>
{
    static constexpr bool value = true;
};

// SFINAE test setup for incoming acceptable target wave size ids
template <typename Target, typename = void>
struct SFINAETestWaveSizeIdWave64
{
    static constexpr bool value = false;
};

// Acceptable target arch wave size ids: WAVE64
template <typename Target>
struct SFINAETestWaveSizeIdWave64<
    Target,
    enable_if_target_wave_size_id_t<Target, amdgcn_target_wave_size_id::WAVE64>>
{
    static constexpr bool value = true;
};

// Test SFINAE enablers with various architectures
TEST(ArchTest, TestSFINAEEnablersGfx9CdnaWave64)
{
    static constexpr auto target = make_amdgcn_gfx9_target<amdgcn_target_id::GFX908>();
    using Target                 = decltype(target);
    EXPECT_EQ(true, SFINAETestTargetIdGfx908OrGfx90a<Target>::value);
    EXPECT_EQ(true, SFINAETestFamilyIdGfx9<Target>::value);
    EXPECT_EQ(true, SFINAETestArchIdCdna<Target>::value);
    EXPECT_EQ(true, SFINAETestWaveSizeIdWave64<Target>::value);
}

TEST(ArchTest, TestSFINAEEnablersGfx11RdnaWave32)
{
    static constexpr auto target = make_amdgcn_gfx11_target<amdgcn_target_id::GFX1100>();
    using Target                 = decltype(target);
    EXPECT_EQ(false, SFINAETestTargetIdGfx908OrGfx90a<Target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<Target>::value);
    EXPECT_EQ(false, SFINAETestArchIdCdna<Target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<Target>::value);
}

TEST(ArchTest, TestSFINAEEnablersGfx12RdnaWave32)
{
    static constexpr auto target = make_amdgcn_gfx12_target<amdgcn_target_id::GFX1200>();
    using Target                 = decltype(target);
    EXPECT_EQ(false, SFINAETestTargetIdGfx908OrGfx90a<Target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<Target>::value);
    EXPECT_EQ(false, SFINAETestArchIdCdna<Target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<Target>::value);
}

TEST(ArchTest, TestSFINAEEnablersHost)
{
    static constexpr auto target = amdgcn_target<>{};
    using Target                 = decltype(target);
    EXPECT_EQ(false, SFINAETestTargetIdGfx908OrGfx90a<Target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<Target>::value);
    EXPECT_EQ(false, SFINAETestArchIdCdna<Target>::value);
    // TODO: Should host be considered as WAVE64 or not? For now, we will consider it as WAVE64
    EXPECT_EQ(true, SFINAETestWaveSizeIdWave64<Target>::value);
}

TEST(ArchTest, TestSFINAEEnablersGfx9CdnaWave32)
{
    static constexpr auto target = amdgcn_target<amdgcn_target_id::GFX908,
                                                 amdgcn_target_family_id::GFX9,
                                                 amdgcn_target_arch_id::CDNA,
                                                 amdgcn_target_wave_size_id::WAVE32>{};
    using Target                 = decltype(target);
    EXPECT_EQ(true, SFINAETestTargetIdGfx908OrGfx90a<Target>::value);
    EXPECT_EQ(true, SFINAETestFamilyIdGfx9<Target>::value);
    EXPECT_EQ(true, SFINAETestArchIdCdna<Target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<Target>::value);
}

TEST(ArchTest, TestSFINAEEnablersMix)
{
    static constexpr auto target = amdgcn_target<amdgcn_target_id::GFX90A,
                                                 amdgcn_target_family_id::GFX12,
                                                 amdgcn_target_arch_id::CDNA,
                                                 amdgcn_target_wave_size_id::WAVE32>{};
    using Target                 = decltype(target);
    EXPECT_EQ(true, SFINAETestTargetIdGfx908OrGfx90a<Target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<Target>::value);
    EXPECT_EQ(true, SFINAETestArchIdCdna<Target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<Target>::value);
}

// Tests make_amdgcn_spirv_target function (amdgcnspirv: target-agnostic, JIT to native at runtime)
TEST(ArchTest, MakeSpirvTargetFields)
{
    constexpr auto target = make_amdgcn_spirv_target();
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::AMDGCN_SPIRV);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::HOST);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::HOST);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::WAVE32);
}

// Tests to_string for the AMDGCN_SPIRV target id
TEST(ArchTest, SpirvTargetIdToString)
{
    EXPECT_STREQ(to_string(amdgcn_target_id::AMDGCN_SPIRV), "AMDGCN_SPIRV");
}

// Tests that the "amdgcnspirv" gcnArchName string maps to AMDGCN_SPIRV
TEST(ArchTest, GcnArchNameStringMapsToSpirv)
{
    EXPECT_EQ(hip_device_prop_gcn_arch_name_to_amdgcn_target_id("amdgcnspirv"),
              amdgcn_target_id::AMDGCN_SPIRV);
}

// For amdgcnspirv, this macro resolves at runtime via __builtin_amdgcn_processor_is(), not compile
// time.
__global__ void test_buffer_resource_3rd_dword_kernel(uint32_t* out)
{
    *out = CK_TILE_BUFFER_RESOURCE_3RD_DWORD;
}

// Expected value per arch, mirroring the bucket table in CK_TILE_BUFFER_RESOURCE_3RD_DWORD's
// __SPIRV__ branch. Returns -1 for arches the macro does not special-case (falls to the gfx9
// default of 0x00020000).
int64_t expected_buffer_resource_3rd_dword(amdgcn_target_id id)
{
    if(id == amdgcn_target_id::GFX1250 || id == amdgcn_target_id::GFX1251)
        return 0;
    for(auto t : {amdgcn_target_id::GFX1100,
                  amdgcn_target_id::GFX1101,
                  amdgcn_target_id::GFX1102,
                  amdgcn_target_id::GFX1103,
                  amdgcn_target_id::GFX1150,
                  amdgcn_target_id::GFX1151,
                  amdgcn_target_id::GFX1152,
                  amdgcn_target_id::GFX1153,
                  amdgcn_target_id::GFX1170,
                  amdgcn_target_id::GFX1171,
                  amdgcn_target_id::GFX1200,
                  amdgcn_target_id::GFX1201})
        if(id == t)
            return 0x31004000;
    for(auto t : {amdgcn_target_id::GFX1030,
                  amdgcn_target_id::GFX1031,
                  amdgcn_target_id::GFX1032,
                  amdgcn_target_id::GFX1033,
                  amdgcn_target_id::GFX1034,
                  amdgcn_target_id::GFX1035,
                  amdgcn_target_id::GFX1036})
        if(id == t)
            return 0x31014000;
    return -1;
}

// Regression test: the SPIR-V runtime-dispatch branch must resolve
// CK_TILE_BUFFER_RESOURCE_3RD_DWORD to the same value as the arch's static __gfxNNN__ compile-time
// case, for every arch it special-cases.
TEST(ArchTest, BufferResource3rdDwordSpirv)
{
    int devCount;
    hipDevice_t dev;
    HIP_CHECK_ERROR(hipGetDevice(&dev));
    HIP_CHECK_ERROR(hipGetDeviceCount(&devCount));

    hipDeviceProp_t devProp;
    HIP_CHECK_ERROR(hipGetDeviceProperties(&devProp, dev));

    auto currentArchId = hip_device_prop_gcn_arch_name_to_amdgcn_target_id(devProp.gcnArchName);
    int64_t expected   = expected_buffer_resource_3rd_dword(currentArchId);
    if(devCount == 0 || expected < 0)
    {
        GTEST_SKIP() << "No expected CK_TILE_BUFFER_RESOURCE_3RD_DWORD value for this arch.";
    }

    uint32_t* d_out;
    HIP_CHECK_ERROR(hipMalloc(&d_out, sizeof(uint32_t)));

    test_buffer_resource_3rd_dword_kernel<<<1, 1>>>(d_out);
    HIP_CHECK_ERROR(hipDeviceSynchronize());

    uint32_t h_out = 0;
    HIP_CHECK_ERROR(hipMemcpy(&h_out, d_out, sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK_ERROR(hipFree(d_out));

    EXPECT_EQ(h_out, static_cast<uint32_t>(expected));
}

#elif 0 // TODO: c++20 tests

// Tests make_amdgcn_gf9_target function
TEST(ArchTest, MakeGfx9TargetFields)
{
    constexpr auto target = make_amdgcn_gfx9_target(amdgcn_target_id::GFX908);
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::GFX908);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::GFX9);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::CDNA);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::WAVE64);
}

// Tests make_amdgcn_gfx11_target function
TEST(ArchTest, MakeGfx11TargetFields)
{
    constexpr auto target = make_amdgcn_gfx11_target(amdgcn_target_id::GFX1100);
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::GFX1100);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::GFX11);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::RDNA);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::WAVE32);
}

// Tests make_amdgcn_gfx12_target function
TEST(ArchTest, MakeGfx12TargetFields)
{
    constexpr auto target = make_amdgcn_gfx12_target(amdgcn_target_id::GFX1200);
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::GFX1200);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::GFX12);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::RDNA);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::WAVE32);
}

// Tests default amdgcn_target
TEST(ArchTest, DefaultTargetIsHost)
{
    constexpr amdgcn_target target{};
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::HOST);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::HOST);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::HOST);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::HOST);
}

// Tests get_compiler_target function on host
TEST(ArchTest, GetCompilerTargetDefaultIsHost)
{
    // By default, get_compiler_target should return HOST arch id because we aren't on device
    auto target = get_compiler_target();
    EXPECT_EQ(target.TARGET_ID, amdgcn_target_id::HOST);
    EXPECT_EQ(target.FAMILY_ID, amdgcn_target_family_id::HOST);
    EXPECT_EQ(target.ARCH_ID, amdgcn_target_arch_id::HOST);
    EXPECT_EQ(target.WAVE_SIZE_ID, amdgcn_target_wave_size_id::HOST);
}

// SFINAE test setup for incoming acceptable target architecture ids
template <amdgcn_target Target, typename = void>
struct SFINAETestTargetIdGfx908OrGfx90a
{
    static constexpr bool value = false;
};

// Acceptable target arch ids: GFX908, GFX90A
template <amdgcn_target Target>
struct SFINAETestTargetIdGfx908OrGfx90a<
    Target,
    enable_if_target_id_t<Target, amdgcn_target_id::GFX908, amdgcn_target_id::GFX90A>>
{
    static constexpr bool value = true;
};

// SFINAE test setup for incoming acceptable target family ids
template <amdgcn_target Target, typename = void>
struct SFINAETestFamilyIdGfx9
{
    static constexpr bool value = false;
};

// Acceptable target arch family ids: GFX9
template <amdgcn_target Target>
struct SFINAETestFamilyIdGfx9<Target,
                              enable_if_target_family_id_t<Target, amdgcn_target_family_id::GFX9>>
{
    static constexpr bool value = true;
};

// SFINAE test setup for incoming acceptable target architecture ids
template <amdgcn_target Target, typename = void>
struct SFINAETestArchIdCdna
{
    static constexpr bool value = false;
};

// Acceptable target arch ids: CDNA
template <amdgcn_target Target>
struct SFINAETestArchIdCdna<Target, enable_if_target_arch_id_t<Target, amdgcn_target_arch_id::CDNA>>
{
    static constexpr bool value = true;
};

// SFINAE test setup for incoming acceptable target wave size ids
template <amdgcn_target Target, typename = void>
struct SFINAETestWaveSizeIdWave64
{
    static constexpr bool value = false;
};

// Acceptable target arch wave size ids: WAVE64
template <amdgcn_target Target>
struct SFINAETestWaveSizeIdWave64<
    Target,
    enable_if_target_wave_size_id_t<Target, amdgcn_target_wave_size_id::WAVE64>>
{
    static constexpr bool value = true;
};

// Test SFINAE enablers with various architectures
TEST(ArchTest, TestSFINAEEnablersGfx9CdnaWave64)
{
    static constexpr auto target =
        amdgcn_target{.TARGET_ID    = amdgcn_target_id::GFX908,
                      .FAMILY_ID    = amdgcn_target_family_id::GFX9,
                      .ARCH_ID      = amdgcn_target_arch_id::CDNA,
                      .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE64};
    EXPECT_EQ(true, SFINAETestTargetIdGfx908OrGfx90a<target>::value);
    EXPECT_EQ(true, SFINAETestFamilyIdGfx9<target>::value);
    EXPECT_EQ(true, SFINAETestArchIdCdna<target>::value);
    EXPECT_EQ(true, SFINAETestWaveSizeIdWave64<target>::value);
}

TEST(ArchTest, TestSFINAEEnablersGfx11RdnaWave32)
{
    static constexpr auto target =
        amdgcn_target{.TARGET_ID    = amdgcn_target_id::GFX1100,
                      .FAMILY_ID    = amdgcn_target_family_id::GFX11,
                      .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                      .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
    EXPECT_EQ(false, SFINAETestTargetIdGfx908OrGfx90a<target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<target>::value);
    EXPECT_EQ(false, SFINAETestArchIdCdna<target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<target>::value);
}

TEST(ArchTest, TestSFINAEEnablersGfx12RdnaWave32)
{
    static constexpr auto target =
        amdgcn_target{.TARGET_ID    = amdgcn_target_id::GFX1200,
                      .FAMILY_ID    = amdgcn_target_family_id::GFX12,
                      .ARCH_ID      = amdgcn_target_arch_id::RDNA,
                      .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
    EXPECT_EQ(false, SFINAETestTargetIdGfx908OrGfx90a<target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<target>::value);
    EXPECT_EQ(false, SFINAETestArchIdCdna<target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<target>::value);
}

TEST(ArchTest, TestSFINAEEnablersHost)
{
    static constexpr auto target = amdgcn_target{.TARGET_ID    = amdgcn_target_id::HOST,
                                                 .FAMILY_ID    = amdgcn_target_family_id::HOST,
                                                 .ARCH_ID      = amdgcn_target_arch_id::HOST,
                                                 .WAVE_SIZE_ID = amdgcn_target_wave_size_id::HOST};
    EXPECT_EQ(false, SFINAETestTargetIdGfx908OrGfx90a<target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<target>::value);
    EXPECT_EQ(false, SFINAETestArchIdCdna<target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<target>::value);
}

TEST(ArchTest, TestSFINAEEnablersGfx9CdnaWave32)
{
    static constexpr auto target =
        amdgcn_target{.TARGET_ID    = amdgcn_target_id::GFX908,
                      .FAMILY_ID    = amdgcn_target_family_id::GFX9,
                      .ARCH_ID      = amdgcn_target_arch_id::CDNA,
                      .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
    EXPECT_EQ(true, SFINAETestTargetIdGfx908OrGfx90a<target>::value);
    EXPECT_EQ(true, SFINAETestFamilyIdGfx9<target>::value);
    EXPECT_EQ(true, SFINAETestArchIdCdna<target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<target>::value);
}

TEST(ArchTest, TestSFINAEEnablersMix)
{
    static constexpr auto target =
        amdgcn_target{.TARGET_ID    = amdgcn_target_id::GFX90A,
                      .FAMILY_ID    = amdgcn_target_family_id::GFX12,
                      .ARCH_ID      = amdgcn_target_arch_id::CDNA,
                      .WAVE_SIZE_ID = amdgcn_target_wave_size_id::WAVE32};
    EXPECT_EQ(true, SFINAETestTargetIdGfx908OrGfx90a<target>::value);
    EXPECT_EQ(false, SFINAETestFamilyIdGfx9<target>::value);
    EXPECT_EQ(true, SFINAETestArchIdCdna<target>::value);
    EXPECT_EQ(false, SFINAETestWaveSizeIdWave64<target>::value);
}

#endif // __cplusplus <= 201703L
