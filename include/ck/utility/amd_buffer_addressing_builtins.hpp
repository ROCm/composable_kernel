// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "data_type.hpp"
#include "ck/utility/amd_buffer_coherence.hpp"
#include "ck/utility/synchronization.hpp"
#if defined(__gfx125__)
#include "ck/utility/amd_address_space.hpp"
#endif

namespace ck {

template <typename T>
union BufferResource
{
    __device__ constexpr BufferResource() : content{} {}

    // 128 bit SGPRs to supply buffer resource in buffer instructions
    // https://rocm-documentation.readthedocs.io/en/latest/GCN_ISA_Manuals/testdocbook.html#vector-memory-buffer-instructions
    int32x4_t content;
    StaticallyIndexedArray<T*, 2> address;
    StaticallyIndexedArray<int32_t, 4> range;
    StaticallyIndexedArray<int32_t, 4> config;
};

template <typename T>
__device__ int32x4_t make_wave_buffer_resource(T* p_wave, index_t element_space_size)
{
    BufferResource<T> wave_buffer_resource;

#if defined(__gfx125__)
    // wavewise base address (57 bit)
    wave_buffer_resource.address(Number<0>{}) = const_cast<remove_cv_t<T>*>(p_wave);
    // wavewise range (45 bit)
    // NOTE: high 6bits is in wave_buffer_resource.range[3], it is overlapped with config dword.
    // because element_space_size only has 32bits, it is safe to assume the high 6bits are 0.
    uint64_t num_records = element_space_size * sizeof(T);
    wave_buffer_resource.range(Number<1>{}) |= (num_records & 0x7f) << 25;
    wave_buffer_resource.range(Number<2>{}) = (num_records >> 7);
    // wavewise setting (26 bit)
    wave_buffer_resource.config(Number<3>{}) = CK_BUFFER_RESOURCE_3RD_DWORD;
#else
    // wavewise base address (64 bit)
    wave_buffer_resource.address(Number<0>{}) = const_cast<remove_cv_t<T>*>(p_wave);
    // wavewise range (32 bit)
    wave_buffer_resource.range(Number<2>{}) = element_space_size * sizeof(T);
#endif
    // wavewise setting (32 bit)
    wave_buffer_resource.config(Number<3>{}) = CK_BUFFER_RESOURCE_3RD_DWORD;

    return wave_buffer_resource.content;
}

#if defined(__gfx125__)
// SW workaround for HW issue: SMEM Buffer Ops Misinterpreting V# NUM_RECORDS (A)
// W/A - set STRIDE (bits 121:108) to 1 for constant address space buffer access
template <typename T>
__device__ int32x4_t make_wave_buffer_resource(T CK_CONSTANT_ADDRESS_SPACE* p_wave,
                                               index_t element_space_size)
{
    BufferResource<T> wave_buffer_resource;

    // Cast constant address space pointer to generic
    wave_buffer_resource.address(Number<0>{}) =
        const_cast<remove_cv_t<T>*>(cast_pointer_to_generic_address_space(p_wave));
    // wavewise range (45 bit)
    uint64_t num_records = element_space_size * sizeof(T);
    wave_buffer_resource.range(Number<1>{}) |= (num_records & 0x7f) << 25;
    wave_buffer_resource.range(Number<2>{}) = (num_records >> 7);
    // wavewise setting (26 bit) with STRIDE=1 at bits 121:108 (bits 25:12 of dword 3)
    wave_buffer_resource.config(Number<3>{}) = CK_BUFFER_RESOURCE_3RD_DWORD | (1 << 12);

    return wave_buffer_resource.content;
}
#endif

template <typename T>
__device__ int32x4_t make_wave_buffer_resource_with_default_range(T* p_wave)
{
    BufferResource<T> wave_buffer_resource;

    // wavewise base address (64 bit)
    wave_buffer_resource.address(Number<0>{}) = const_cast<remove_cv_t<T>*>(p_wave);
    // wavewise range (32 bit)
    wave_buffer_resource.range(Number<2>{}) = 0xffffffff; // max possible range
    // wavewise setting (32 bit)
    wave_buffer_resource.config(Number<3>{}) = CK_BUFFER_RESOURCE_3RD_DWORD;

    return wave_buffer_resource.content;
}

#if defined(__gfx125__)
// SW workaround for HW issue: SMEM Buffer Ops Misinterpreting V# NUM_RECORDS (A)
// W/A - set STRIDE (bits 121:108) to 1 for constant address space buffer access
template <typename T>
__device__ int32x4_t
make_wave_buffer_resource_with_default_range(T CK_CONSTANT_ADDRESS_SPACE* p_wave)
{
    BufferResource<T> wave_buffer_resource;

    // Cast constant address space pointer to generic
    wave_buffer_resource.address(Number<0>{}) =
        const_cast<remove_cv_t<T>*>(cast_pointer_to_generic_address_space(p_wave));
    // wavewise range (32 bit)
    wave_buffer_resource.range(Number<2>{}) = 0xffffffff; // max possible range
    // wavewise setting (32 bit) with STRIDE=1 at bits 121:108 (bits 25:12 of dword 3)
    wave_buffer_resource.config(Number<3>{}) = CK_BUFFER_RESOURCE_3RD_DWORD | (1 << 12);

    return wave_buffer_resource.content;
}
#endif

template <typename T>
__device__ __amdgpu_buffer_rsrc_t make_wave_buffer_resource_new(T* p_wave,
                                                                index_t element_space_size)
{
    // wavewise base address (64 bit)
    auto p         = const_cast<remove_cv_t<T>*>(p_wave);
    int32_t stride = 0;
    uint32_t num   = static_cast<uint32_t>(element_space_size) * static_cast<uint32_t>(sizeof(T));
    auto flags     = CK_BUFFER_RESOURCE_3RD_DWORD;

    return __builtin_amdgcn_make_buffer_rsrc(p, stride, num, flags);
}

#if defined(__gfx125__)
// SW workaround for HW issue: SMEM Buffer Ops Misinterpreting V# NUM_RECORDS (A)
// W/A - set STRIDE to 1 for constant address space buffer access
template <typename T>
__device__ __amdgpu_buffer_rsrc_t make_wave_buffer_resource_new(T CK_CONSTANT_ADDRESS_SPACE* p_wave,
                                                                index_t element_space_size)
{
    // Cast constant address space pointer to generic and set stride = 1
    auto p         = const_cast<remove_cv_t<T>*>(cast_pointer_to_generic_address_space(p_wave));
    int32_t stride = 1; // stride = 1 for constant address space buffer access
    uint32_t num   = static_cast<uint32_t>(element_space_size) * static_cast<uint32_t>(sizeof(T));
    auto flags     = CK_BUFFER_RESOURCE_3RD_DWORD;

    return __builtin_amdgcn_make_buffer_rsrc(p, stride, num, flags);
}
#endif

template <typename T>
__device__ __amdgpu_buffer_rsrc_t make_wave_buffer_resource_with_default_range_new(T* p_wave)
{
    // wavewise base address (64 bit)
    auto p         = const_cast<remove_cv_t<T>*>(p_wave);
    int32_t stride = 0;
    int32_t num    = 0xffffffff;
    auto flags     = CK_BUFFER_RESOURCE_3RD_DWORD;

    return __builtin_amdgcn_make_buffer_rsrc(p, stride, num, flags);
}

#if defined(__gfx125__)
// SW workaround for HW issue: SMEM Buffer Ops Misinterpreting V# NUM_RECORDS (A)
// W/A - set STRIDE to 1 for constant address space buffer access
template <typename T>
__device__ __amdgpu_buffer_rsrc_t
make_wave_buffer_resource_with_default_range_new(T CK_CONSTANT_ADDRESS_SPACE* p_wave)
{
    // Cast constant address space pointer to generic and set stride = 1
    auto p         = const_cast<remove_cv_t<T>*>(cast_pointer_to_generic_address_space(p_wave));
    int32_t stride = 1; // stride = 1 for constant address space buffer access
    int32_t num    = 0xffffffff;
    auto flags     = CK_BUFFER_RESOURCE_3RD_DWORD;

    return __builtin_amdgcn_make_buffer_rsrc(p, stride, num, flags);
}
#endif

// buffer atomic-add fp16
__device__ half2_t llvm_amdgcn_raw_buffer_atomic_add_fp16x2(
    half2_t vdata,
    int32x4_t rsrc,
    index_t voffset,
    index_t soffset,
    index_t glc_slc) __asm("llvm.amdgcn.raw.buffer.atomic.fadd.v2f16");

// buffer atomic-add i32
__device__ int32_t llvm_amdgcn_raw_buffer_atomic_add_i32(
    int32_t vdata,
    int32x4_t rsrc,
    index_t voffset,
    index_t soffset,
    index_t glc_slc) __asm("llvm.amdgcn.raw.buffer.atomic.add.i32");

// buffer atomic-add fp32
__device__ float llvm_amdgcn_raw_buffer_atomic_add_fp32(
    float vdata,
    int32x4_t rsrc,
    index_t voffset,
    index_t soffset,
    index_t glc_slc) __asm("llvm.amdgcn.raw.buffer.atomic.fadd.f32");

// buffer atomic-add fp32
__device__ double
llvm_amdgcn_raw_buffer_atomic_max_fp64(double vdata,
                                       int32x4_t rsrc, // dst_wave_buffer_resource
                                       int voffset,    // dst_thread_addr_offset
                                       int soffset,    // dst_wave_addr_offset
                                       int glc_slc) __asm("llvm.amdgcn.raw.buffer.atomic.fmax.f64");

#if defined(__gfx125__)
// buffer atomic-add fp64 (gfx1250+)
__device__ double
llvm_amdgcn_raw_buffer_atomic_add_fp64(double vdata,
                                       int32x4_t rsrc, // dst_wave_buffer_resource
                                       int voffset,    // dst_thread_addr_offset
                                       int soffset,    // dst_wave_addr_offset
                                       int glc_slc) __asm("llvm.amdgcn.raw.buffer.atomic.fadd.f64");
#endif

template <index_t N, AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ typename vector_type<int8_t, N>::type
amd_buffer_load_impl_raw(__amdgpu_buffer_rsrc_t src_wave_buffer_resource,
                         index_t src_thread_addr_offset,
                         index_t src_wave_addr_offset)
{
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32 || N == 64,
                  "wrong! not implemented");

    if constexpr(N == 1)
    {
        return __builtin_amdgcn_raw_buffer_load_b8(src_wave_buffer_resource,
                                                   src_thread_addr_offset,
                                                   src_wave_addr_offset,
                                                   static_cast<index_t>(coherence));
    }
    else if constexpr(N == 2)
    {

        int16_t tmp = __builtin_amdgcn_raw_buffer_load_b16(src_wave_buffer_resource,
                                                           src_thread_addr_offset,
                                                           src_wave_addr_offset,
                                                           static_cast<index_t>(coherence));

        return bit_cast<int8x2_t>(tmp);
    }
    else if constexpr(N == 4)
    {
        int32_t tmp = __builtin_amdgcn_raw_buffer_load_b32(src_wave_buffer_resource,
                                                           src_thread_addr_offset,
                                                           src_wave_addr_offset,
                                                           static_cast<index_t>(coherence));

        return bit_cast<int8x4_t>(tmp);
    }
    else if constexpr(N == 8)
    {
        auto tmp = __builtin_amdgcn_raw_buffer_load_b64(src_wave_buffer_resource,
                                                        src_thread_addr_offset,
                                                        src_wave_addr_offset,
                                                        static_cast<index_t>(coherence));

        return bit_cast<int8x8_t>(tmp);
    }
    else if constexpr(N == 16)
    {
        auto tmp = __builtin_amdgcn_raw_buffer_load_b128(src_wave_buffer_resource,
                                                         src_thread_addr_offset,
                                                         src_wave_addr_offset,
                                                         static_cast<index_t>(coherence));
        return bit_cast<int8x16_t>(tmp);
    }
    else if constexpr(N == 32)
    {
        int32x4_t tmp0 = bit_cast<int32x4_t>(
            __builtin_amdgcn_raw_buffer_load_b128(src_wave_buffer_resource,
                                                  src_thread_addr_offset,
                                                  src_wave_addr_offset,
                                                  static_cast<index_t>(coherence)));
        int32x4_t tmp1 = bit_cast<int32x4_t>(
            __builtin_amdgcn_raw_buffer_load_b128(src_wave_buffer_resource,
                                                  src_thread_addr_offset,
                                                  src_wave_addr_offset + 4 * sizeof(int32_t),
                                                  static_cast<index_t>(coherence)));
        vector_type<int32_t, 8> tmp;

        tmp.AsType<int32x4_t>()(Number<0>{}) = tmp0;
        tmp.AsType<int32x4_t>()(Number<1>{}) = tmp1;

        return bit_cast<int8x32_t>(tmp);
    }
    else if constexpr(N == 64)
    {
        int32x4_t tmp0 = bit_cast<int32x4_t>(
            __builtin_amdgcn_raw_buffer_load_b128(src_wave_buffer_resource,
                                                  src_thread_addr_offset,
                                                  src_wave_addr_offset,
                                                  static_cast<index_t>(coherence)));
        int32x4_t tmp1 = bit_cast<int32x4_t>(
            __builtin_amdgcn_raw_buffer_load_b128(src_wave_buffer_resource,
                                                  src_thread_addr_offset,
                                                  src_wave_addr_offset + 4 * sizeof(int32_t),
                                                  static_cast<index_t>(coherence)));
        int32x4_t tmp2 = bit_cast<int32x4_t>(
            __builtin_amdgcn_raw_buffer_load_b128(src_wave_buffer_resource,
                                                  src_thread_addr_offset,
                                                  src_wave_addr_offset + 8 * sizeof(int32_t),
                                                  static_cast<index_t>(coherence)));
        int32x4_t tmp3 = bit_cast<int32x4_t>(
            __builtin_amdgcn_raw_buffer_load_b128(src_wave_buffer_resource,
                                                  src_thread_addr_offset,
                                                  src_wave_addr_offset + 12 * sizeof(int32_t),
                                                  static_cast<index_t>(coherence)));

        vector_type<int32_t, 16> tmp;

        tmp.AsType<int32x4_t>()(Number<0>{}) = tmp0;
        tmp.AsType<int32x4_t>()(Number<1>{}) = tmp1;
        tmp.AsType<int32x4_t>()(Number<2>{}) = tmp2;
        tmp.AsType<int32x4_t>()(Number<3>{}) = tmp3;

        return bit_cast<int8x64_t>(tmp);
    }
}

template <typename T,
          index_t N,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ typename vector_type<T, N>::type
amd_buffer_load_impl(__amdgpu_buffer_rsrc_t src_wave_buffer_resource,
                     index_t src_thread_addr_offset,
                     index_t src_wave_addr_offset)
{
    static_assert(
        (is_same<T, double>::value && (N == 1 || N == 2 || N == 4 || N == 8)) ||
            (is_same<T, float>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, half_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, bhalf_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, int32_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, f8_t>::value &&
             (N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32)) ||
            (is_same<T, bf8_t>::value &&
             (N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32)) ||
            (is_same<T, int8_t>::value &&
             (N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32)) ||
            (is_same<T, uint8_t>::value &&
             (N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32)) ||
            (is_same<T, pk_i4_t>::value &&
             (N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32)),
        "wrong! not implemented");

    using r_t     = typename vector_type<T, N>::type;
    auto raw_data = amd_buffer_load_impl_raw<sizeof(T) * N, coherence>(
        src_wave_buffer_resource, src_thread_addr_offset, src_wave_addr_offset);
    return bit_cast<r_t>(raw_data);
}

template <index_t N, AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void
amd_buffer_store_impl_raw(const typename vector_type<int8_t, N>::type src_thread_data,
                          __amdgpu_buffer_rsrc_t dst_wave_buffer_resource,
                          index_t dst_thread_addr_offset,
                          index_t dst_wave_addr_offset)
{
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32 || N == 64,
                  "wrong! not implemented");

    if constexpr(N == 1)
    {
        __builtin_amdgcn_raw_buffer_store_b8(src_thread_data,
                                             dst_wave_buffer_resource,
                                             dst_thread_addr_offset,
                                             dst_wave_addr_offset,
                                             static_cast<index_t>(coherence));
    }
    else if constexpr(N == 2)
    {

        __builtin_amdgcn_raw_buffer_store_b16(bit_cast<int16_t>(src_thread_data),
                                              dst_wave_buffer_resource,
                                              dst_thread_addr_offset,
                                              dst_wave_addr_offset,
                                              static_cast<index_t>(coherence));
    }
    else if constexpr(N == 4)
    {
        __builtin_amdgcn_raw_buffer_store_b32(bit_cast<int32_t>(src_thread_data),
                                              dst_wave_buffer_resource,
                                              dst_thread_addr_offset,
                                              dst_wave_addr_offset,
                                              static_cast<index_t>(coherence));
    }
    else if constexpr(N == 8)
    {
        __builtin_amdgcn_raw_buffer_store_b64(bit_cast<uint32x2_t>(src_thread_data),
                                              dst_wave_buffer_resource,
                                              dst_thread_addr_offset,
                                              dst_wave_addr_offset,
                                              static_cast<index_t>(coherence));
    }
    else if constexpr(N == 16)
    {
        __builtin_amdgcn_raw_buffer_store_b128(bit_cast<uint32x4_t>(src_thread_data),
                                               dst_wave_buffer_resource,
                                               dst_thread_addr_offset,
                                               dst_wave_addr_offset,
                                               static_cast<index_t>(coherence));
    }
    else if constexpr(N == 32)
    {
        vector_type<uint32_t, 8> tmp{bit_cast<uint32x8_t>(src_thread_data)};

        __builtin_amdgcn_raw_buffer_store_b128(tmp.template AsType<uint32x4_t>()[Number<0>{}],
                                               dst_wave_buffer_resource,
                                               dst_thread_addr_offset,
                                               dst_wave_addr_offset,
                                               static_cast<index_t>(coherence));

        __builtin_amdgcn_raw_buffer_store_b128(tmp.template AsType<uint32x4_t>()[Number<1>{}],
                                               dst_wave_buffer_resource,
                                               dst_thread_addr_offset,
                                               dst_wave_addr_offset + sizeof(int32_t) * 4,
                                               static_cast<index_t>(coherence));
    }
    else if constexpr(N == 64)
    {
        vector_type<uint32_t, 16> tmp{bit_cast<uint32x16_t>(src_thread_data)};

        __builtin_amdgcn_raw_buffer_store_b128(tmp.template AsType<uint32x4_t>()[Number<0>{}],
                                               dst_wave_buffer_resource,
                                               dst_thread_addr_offset,
                                               dst_wave_addr_offset,
                                               static_cast<index_t>(coherence));

        __builtin_amdgcn_raw_buffer_store_b128(tmp.template AsType<uint32x4_t>()[Number<1>{}],
                                               dst_wave_buffer_resource,
                                               dst_thread_addr_offset,
                                               dst_wave_addr_offset + sizeof(int32_t) * 4,
                                               static_cast<index_t>(coherence));

        __builtin_amdgcn_raw_buffer_store_b128(tmp.template AsType<uint32x4_t>()[Number<2>{}],
                                               dst_wave_buffer_resource,
                                               dst_thread_addr_offset,
                                               dst_wave_addr_offset + sizeof(int32_t) * 8,
                                               static_cast<index_t>(coherence));

        __builtin_amdgcn_raw_buffer_store_b128(tmp.template AsType<uint32x4_t>()[Number<3>{}],
                                               dst_wave_buffer_resource,
                                               dst_thread_addr_offset,
                                               dst_wave_addr_offset + sizeof(int32_t) * 12,
                                               static_cast<index_t>(coherence));
    }
}

template <typename T,
          index_t N,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_buffer_store_impl(const typename vector_type<T, N>::type src_thread_data,
                                      __amdgpu_buffer_rsrc_t dst_wave_buffer_resource,
                                      index_t dst_thread_addr_offset,
                                      index_t dst_wave_addr_offset)
{
    static_assert(
        (is_same<T, double>::value && (N == 1 || N == 2 || N == 4 || N == 8)) ||
            (is_same<T, float>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, half_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, bhalf_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, int32_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, f8_fnuz_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, bf8_fnuz_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, fp8_storage_t>::value &&
             (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)) ||
            (is_same<T, int8_t>::value && (N == 1 || N == 2 || N == 4 || N == 8 || N == 16)),
        "wrong! not implemented");

    using r_t = typename vector_type<int8_t, sizeof(T) * N>::type;

    amd_buffer_store_impl_raw<sizeof(T) * N, coherence>(bit_cast<r_t>(src_thread_data),
                                                        dst_wave_buffer_resource,
                                                        dst_thread_addr_offset,
                                                        dst_wave_addr_offset);
}

template <typename T, index_t N>
__device__ void amd_global_atomic_add_impl(const typename vector_type<T, N>::type src_thread_data,
                                           T* addr)
{
    static_assert((is_same<T, bhalf_t>::value && (N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, half_t>::value && (N == 2 || N == 4 || N == 8)) ||
                      is_same<T, float>::value,
                  "wrong! not implemented");

    if constexpr(is_same<T, half_t>::value)
    {
        vector_type<half_t, N> tmp{src_thread_data};
        static_for<0, N / 2, 1>{}([&](auto i) {
            __builtin_amdgcn_global_atomic_fadd_v2f16(bit_cast<half2_t*>(addr) + i,
                                                      tmp.template AsType<half2_t>()[i]);
        });
    }
#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx12__)
    else if constexpr(is_same<T, bhalf_t>::value)
    {
        vector_type<bhalf_t, N> tmp{src_thread_data};
        static_for<0, N / 2, 1>{}([&](auto i) {
            __builtin_amdgcn_global_atomic_fadd_v2bf16(bit_cast<bhalf2_t*>(addr) + i,
                                                       tmp.template AsType<bhalf2_t>()[i]);
        });
    }
#endif
    else if constexpr(is_same<T, float>::value)
    {
        vector_type<float, N> tmp{src_thread_data};
        static_for<0, N, 1>{}([&](auto i) {
            __builtin_amdgcn_global_atomic_fadd_f32(bit_cast<float*>(addr) + i,
                                                    tmp.template AsType<float>()[i]);
        });
    }
}

template <typename T, index_t N>
__device__ void amd_buffer_atomic_add_impl(const typename vector_type<T, N>::type src_thread_data,
                                           int32x4_t dst_wave_buffer_resource,
                                           index_t dst_thread_addr_offset,
                                           index_t dst_wave_addr_offset)
{
    static_assert((is_same<T, float>::value && (N == 1 || N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, half_t>::value && (N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, int32_t>::value && (N == 1 || N == 2 || N == 4 || N == 8))
#if defined(__gfx125__)
                      || (is_same<T, double>::value && (N == 1 || N == 2 || N == 4 || N == 8))
#endif
                      ,
                  "wrong! not implemented");

#if defined(__gfx125__)
    // gfx1250 requires DEVICE scope for cross-CU buffer atomics; CU scope is sufficient elsewhere.
    constexpr int coherence_flag = static_cast<int>(AmdBufferCoherenceEnum::DEVICE);
#else
    constexpr int coherence_flag = static_cast<int>(AmdBufferCoherenceEnum::DefaultCoherence);
#endif

    if constexpr(is_same<T, float>::value)
    {
        if constexpr(N == 1)
        {
            llvm_amdgcn_raw_buffer_atomic_add_fp32(src_thread_data,
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset,
                                                   coherence_flag);
        }
        else
        {
            vector_type<float, N> tmp{src_thread_data};
            static_for<0, N, 1>{}([&](auto i) {
                llvm_amdgcn_raw_buffer_atomic_add_fp32(tmp.template AsType<float>()[i],
                                                       dst_wave_buffer_resource,
                                                       dst_thread_addr_offset,
                                                       dst_wave_addr_offset + i * sizeof(float),
                                                       coherence_flag);
            });
        }
    }
    else if constexpr(is_same<T, half_t>::value)
    {
        if constexpr(N == 2)
        {
            llvm_amdgcn_raw_buffer_atomic_add_fp16x2(src_thread_data,
                                                     dst_wave_buffer_resource,
                                                     dst_thread_addr_offset,
                                                     dst_wave_addr_offset,
                                                     coherence_flag);
        }
        else if constexpr(N == 4)
        {
            vector_type<half_t, 4> tmp{src_thread_data};

            static_for<0, 2, 1>{}([&](auto i) {
                llvm_amdgcn_raw_buffer_atomic_add_fp16x2(tmp.AsType<half2_t>()[i],
                                                         dst_wave_buffer_resource,
                                                         dst_thread_addr_offset,
                                                         dst_wave_addr_offset + i * sizeof(half2_t),
                                                         coherence_flag);
            });
        }
        else if constexpr(N == 8)
        {
            vector_type<half_t, 8> tmp{src_thread_data};

            static_for<0, 4, 1>{}([&](auto i) {
                llvm_amdgcn_raw_buffer_atomic_add_fp16x2(tmp.AsType<half2_t>()[i],
                                                         dst_wave_buffer_resource,
                                                         dst_thread_addr_offset,
                                                         dst_wave_addr_offset + i * sizeof(half2_t),
                                                         coherence_flag);
            });
        }
    }
    else if constexpr(is_same<T, int32_t>::value)
    {
        if constexpr(N == 1)
        {
            llvm_amdgcn_raw_buffer_atomic_add_i32(src_thread_data,
                                                  dst_wave_buffer_resource,
                                                  dst_thread_addr_offset,
                                                  dst_wave_addr_offset,
                                                  coherence_flag);
        }
        else
        {
            vector_type<int32_t, N> tmp{src_thread_data};
            static_for<0, N, 1>{}([&](auto i) {
                llvm_amdgcn_raw_buffer_atomic_add_i32(tmp.template AsType<int32_t>()[i],
                                                      dst_wave_buffer_resource,
                                                      dst_thread_addr_offset,
                                                      dst_wave_addr_offset + i * sizeof(int32_t),
                                                      coherence_flag);
            });
        }
    }
#if defined(__gfx125__)
    else if constexpr(is_same<T, double>::value)
    {
        vector_type<double, N> tmp{src_thread_data};
        static_for<0, N, 1>{}([&](auto i) {
            llvm_amdgcn_raw_buffer_atomic_add_fp64(tmp.template AsType<double>()[i],
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset + i * sizeof(double),
                                                   coherence_flag);
        });
    }
#endif
}

template <typename T, index_t N>
__device__ void amd_buffer_atomic_max_impl(const typename vector_type<T, N>::type src_thread_data,
                                           int32x4_t dst_wave_buffer_resource,
                                           index_t dst_thread_addr_offset,
                                           index_t dst_wave_addr_offset)
{
    static_assert((is_same<T, double>::value && (N == 1 || N == 2 || N == 4)),
                  "wrong! not implemented");
    if constexpr(is_same<T, double>::value)
    {
        if constexpr(N == 1)
        {
            llvm_amdgcn_raw_buffer_atomic_max_fp64(src_thread_data,
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset,
                                                   0);
        }
        else if constexpr(N == 2)
        {
            vector_type<double, 2> tmp{src_thread_data};

            llvm_amdgcn_raw_buffer_atomic_max_fp64(tmp.AsType<double>()[Number<0>{}],
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset,
                                                   0);

            llvm_amdgcn_raw_buffer_atomic_max_fp64(tmp.AsType<double>()[Number<1>{}],
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset + sizeof(double),
                                                   0);
        }
        else if constexpr(N == 4)
        {
            vector_type<double, 4> tmp{src_thread_data};

            llvm_amdgcn_raw_buffer_atomic_max_fp64(tmp.AsType<double>()[Number<0>{}],
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset,
                                                   0);

            llvm_amdgcn_raw_buffer_atomic_max_fp64(tmp.AsType<double>()[Number<1>{}],
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset + sizeof(double),
                                                   0);

            llvm_amdgcn_raw_buffer_atomic_max_fp64(tmp.AsType<double>()[Number<2>{}],
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset + 2 * sizeof(double),
                                                   0);

            llvm_amdgcn_raw_buffer_atomic_max_fp64(tmp.AsType<double>()[Number<3>{}],
                                                   dst_wave_buffer_resource,
                                                   dst_thread_addr_offset,
                                                   dst_wave_addr_offset + 3 * sizeof(double),
                                                   0);
        }
    }
}

// A two-component element (complex_t) is loaded and stored as 2 * N values of its component
// type, which amd_buffer_load_impl and amd_buffer_store_impl support.
template <typename T, index_t N, AmdBufferCoherenceEnum coherence>
__device__ typename vector_type_maker<T, N>::type::type
amd_buffer_load_impl_two_component(__amdgpu_buffer_rsrc_t resource, index_t addr_offset)
{
    using component_t = typename T::component_type;
    return bit_cast<typename vector_type_maker<T, N>::type::type>(
        amd_buffer_load_impl<component_t, 2 * N, coherence>(resource, addr_offset, 0));
}

template <typename T, index_t N, AmdBufferCoherenceEnum coherence>
__device__ void
amd_buffer_store_impl_two_component(const typename vector_type_maker<T, N>::type::type data,
                                    __amdgpu_buffer_rsrc_t resource,
                                    index_t addr_offset)
{
    using component_t = typename T::component_type;
    amd_buffer_store_impl<component_t, 2 * N, coherence>(
        bit_cast<typename vector_type<component_t, 2 * N>::type>(data), resource, addr_offset, 0);
}

// buffer_load requires:
//   1) p_src_wave must point to global memory space
//   2) p_src_wave must be a wavewise pointer.
// It is user's responsibility to make sure that is true.
template <typename T,
          index_t N,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence,
          bool UseOobOffsetTrick           = CK_EXPERIMENTAL_USE_BUFFER_LOAD_OOB_CHECK_OFFSET_TRICK>
__device__ typename vector_type_maker<T, N>::type::type
amd_buffer_load_invalid_element_return_zero(const T* p_src_wave,
                                            index_t src_thread_element_offset,
                                            bool src_thread_element_valid,
                                            index_t src_element_space_size)
{
    const __amdgpu_buffer_rsrc_t src_wave_buffer_resource =
        make_wave_buffer_resource_new(p_src_wave, src_element_space_size);

    index_t src_thread_addr_offset = src_thread_element_offset * sizeof(T);

    using vector_t = typename vector_type_maker<T, N>::type::type;
    using scalar_t = typename scalar_type<vector_t>::type;

    constexpr index_t vector_size = scalar_type<vector_t>::vector_size;

    if constexpr(is_two_component_type<T>::value && UseOobOffsetTrick)
    {
        uint32_t src_addr_shift = src_thread_element_valid ? 0 : 0x80000000;
        return amd_buffer_load_impl_two_component<T, N, coherence>(
            src_wave_buffer_resource, src_addr_shift + src_thread_addr_offset);
    }
    else if constexpr(is_two_component_type<T>::value)
    {
        const vector_t tmp = amd_buffer_load_impl_two_component<T, N, coherence>(
            src_wave_buffer_resource, src_thread_addr_offset);
        return src_thread_element_valid ? tmp : vector_t{};
    }
    else if constexpr(UseOobOffsetTrick)
    {
        uint32_t src_addr_shift = src_thread_element_valid ? 0 : 0x80000000;
        return amd_buffer_load_impl<scalar_t, vector_size, coherence>(
            src_wave_buffer_resource, src_addr_shift + src_thread_addr_offset, 0);
    }
    else
    {
        vector_t tmp{amd_buffer_load_impl<scalar_t, vector_size, coherence>(
            src_wave_buffer_resource, src_thread_addr_offset, 0)};
        return src_thread_element_valid ? tmp : vector_t(0);
    }
}

// buffer_load requires:
//   1) p_src_wave must point to global memory space
//   2) p_src_wave must be a wavewise pointer.
// It is user's responsibility to make sure that is true.
template <typename T,
          index_t N,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ typename vector_type_maker<T, N>::type::type
amd_buffer_load_invalid_element_return_customized_value(const T* p_src_wave,
                                                        index_t src_thread_element_offset,
                                                        bool src_thread_element_valid,
                                                        index_t src_element_space_size,
                                                        T customized_value)
{
    const __amdgpu_buffer_rsrc_t src_wave_buffer_resource =
        make_wave_buffer_resource_new(p_src_wave, src_element_space_size);

    index_t src_thread_addr_offset = src_thread_element_offset * sizeof(T);

    using vector_t = typename vector_type_maker<T, N>::type::type;
    using scalar_t = typename scalar_type<vector_t>::type;

    constexpr index_t vector_size = scalar_type<vector_t>::vector_size;

    if constexpr(is_two_component_type<T>::value)
    {
        const vector_t tmp = amd_buffer_load_impl_two_component<T, N, coherence>(
            src_wave_buffer_resource, src_thread_addr_offset);
        return src_thread_element_valid ? tmp : vector_t(customized_value);
    }
    else
    {
        vector_t tmp{amd_buffer_load_impl<scalar_t, vector_size, coherence>(
            src_wave_buffer_resource, src_thread_addr_offset, 0)};

        return src_thread_element_valid ? tmp : vector_t(customized_value);
    }
}

// buffer_store requires:
//   1) p_dst_wave must point to global memory
//   2) p_dst_wave must be a wavewise pointer.
// It is user's responsibility to make sure that is true.
template <typename T,
          index_t N,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_buffer_store(const typename vector_type_maker<T, N>::type::type src_thread_data,
                                 T* p_dst_wave,
                                 const index_t dst_thread_element_offset,
                                 const bool dst_thread_element_valid,
                                 const index_t dst_element_space_size)
{
    const __amdgpu_buffer_rsrc_t dst_wave_buffer_resource =
        make_wave_buffer_resource_new(p_dst_wave, dst_element_space_size);

    index_t dst_thread_addr_offset = dst_thread_element_offset * sizeof(T);

    using vector_t                = typename vector_type_maker<T, N>::type::type;
    using scalar_t                = typename scalar_type<vector_t>::type;
    constexpr index_t vector_size = scalar_type<vector_t>::vector_size;

#if CK_EXPERIMENTAL_USE_BUFFER_STORE_OOB_CHECK_OFFSET_TRICK
    uint32_t dst_addr_shift = dst_thread_element_valid ? 0 : 0x80000000;
    if constexpr(is_two_component_type<T>::value)
    {
        amd_buffer_store_impl_two_component<T, N, coherence>(
            src_thread_data, dst_wave_buffer_resource, dst_addr_shift + dst_thread_addr_offset);
    }
    else
    {
        amd_buffer_store_impl<scalar_t, vector_size, coherence>(
            src_thread_data, dst_wave_buffer_resource, dst_addr_shift + dst_thread_addr_offset, 0);
    }
#else
    if(dst_thread_element_valid)
    {
        if constexpr(is_two_component_type<T>::value)
        {
            amd_buffer_store_impl_two_component<T, N, coherence>(
                src_thread_data, dst_wave_buffer_resource, dst_thread_addr_offset);
        }
        else
        {
            amd_buffer_store_impl<scalar_t, vector_size, coherence>(
                src_thread_data, dst_wave_buffer_resource, dst_thread_addr_offset, 0);
        }
    }
#endif
}

// buffer_atomic_add requires:
//   1) p_dst_wave must point to global memory
//   2) p_dst_wave must be a wavewise pointer.
// It is user's responsibility to make sure that is true.
template <typename T, index_t N>
__device__ void
amd_buffer_atomic_add(const typename vector_type_maker<T, N>::type::type src_thread_data,
                      T* p_dst_wave,
                      const index_t dst_thread_element_offset,
                      const bool dst_thread_element_valid,
                      const index_t dst_element_space_size)
{
    const int32x4_t dst_wave_buffer_resource =
        make_wave_buffer_resource(p_dst_wave, dst_element_space_size);

    index_t dst_thread_addr_offset = dst_thread_element_offset * sizeof(T);

    using vector_t                = typename vector_type_maker<T, N>::type::type;
    using scalar_t                = typename scalar_type<vector_t>::type;
    constexpr index_t vector_size = scalar_type<vector_t>::vector_size;

#ifdef __gfx125__
    if constexpr(is_same<T, bhalf_t>::value || is_same<T, half_t>::value ||
                 is_same<T, float>::value)
#else
    if constexpr(is_same<T, bhalf_t>::value)
#endif
    {
        if(dst_thread_element_valid)
        {
            amd_global_atomic_add_impl<scalar_t, vector_size>(
                src_thread_data, p_dst_wave + dst_thread_element_offset);
        }
    }
    else
    {
#if CK_EXPERIMENTAL_USE_BUFFER_ATOMIC_ADD_OOB_CHECK_OFFSET_TRICK
        uint32_t dst_addr_shift = dst_thread_element_valid ? 0 : 0x80000000;

        amd_buffer_atomic_add_impl<scalar_t, vector_size>(
            src_thread_data, dst_wave_buffer_resource, dst_addr_shift + dst_thread_addr_offset, 0);
#else
        if(dst_thread_element_valid)
        {
            amd_buffer_atomic_add_impl<scalar_t, vector_size>(
                src_thread_data, dst_wave_buffer_resource, dst_thread_addr_offset, 0);
        }
#endif
    }
}

// buffer_atomic_max requires:
//   1) p_dst_wave must point to global memory
//   2) p_dst_wave must be a wavewise pointer.
// It is user's responsibility to make sure that is true.
template <typename T, index_t N>
__device__ void
amd_buffer_atomic_max(const typename vector_type_maker<T, N>::type::type src_thread_data,
                      T* p_dst_wave,
                      const index_t dst_thread_element_offset,
                      const bool dst_thread_element_valid,
                      const index_t dst_element_space_size)
{
    const int32x4_t dst_wave_buffer_resource =
        make_wave_buffer_resource(p_dst_wave, dst_element_space_size);

    index_t dst_thread_addr_offset = dst_thread_element_offset * sizeof(T);

    using vector_t                = typename vector_type_maker<T, N>::type::type;
    using scalar_t                = typename scalar_type<vector_t>::type;
    constexpr index_t vector_size = scalar_type<vector_t>::vector_size;

#if CK_EXPERIMENTAL_USE_BUFFER_ATOMIC_MAX_OOB_CHECK_OFFSET_TRICK
    uint32_t dst_addr_shift = dst_thread_element_valid ? 0 : 0x80000000;

    amd_buffer_atomic_max_impl<scalar_t, vector_size>(
        src_thread_data, dst_wave_buffer_resource, dst_addr_shift + dst_thread_addr_offset, 0);
#else
    if(dst_thread_element_valid)
    {
        amd_buffer_atomic_max_impl<scalar_t, vector_size>(
            src_thread_data, dst_wave_buffer_resource, dst_thread_addr_offset, 0);
    }
#endif
}

// Direct loads from global to LDS.
__device__ void
llvm_amdgcn_raw_buffer_load_lds(int32x4_t rsrc,
                                __attribute__((address_space(3))) uint32_t* lds_ptr,
                                index_t size,
                                index_t voffset,
                                index_t soffset,
                                index_t offset,
                                index_t aux) __asm("llvm.amdgcn.raw.buffer.load.lds");

// Same as above but takes the new-style buffer resource and a runtime size (the
// __builtin_amdgcn_raw_ptr_buffer_load_lds requires a compile-time immediate size, which is too
// restrictive here).
__device__ void
llvm_amdgcn_raw_ptr_buffer_load_lds(__amdgpu_buffer_rsrc_t rsrc,
                                    __attribute__((address_space(3))) uint32_t* lds_ptr,
                                    index_t size,
                                    index_t voffset,
                                    index_t soffset,
                                    index_t offset,
                                    index_t aux) __asm("llvm.amdgcn.raw.ptr.buffer.load.lds");

#ifndef __HIPCC_RTC__
template <typename T, index_t NumElemsPerThread>
__device__ void amd_direct_load_global_to_lds(const T* global_base_ptr,
                                              const index_t global_offset,
                                              T* lds_base_ptr,
                                              const index_t lds_offset,
                                              const bool is_valid,
                                              const index_t src_element_space_size)
{
    // Direct loads require that each thread reads and writes a multiple of DWORDs (4 bytes).
    // For gfx950: supports 1, 3, or 4 DWORDs per thread
    // For gfx942: supports exactly 1 DWORD per thread
    constexpr auto bytes_per_thread = sizeof(T) * NumElemsPerThread;
#if defined(__gfx950__)
    constexpr auto dword_bytes = 4;
    static_assert(bytes_per_thread == dword_bytes || bytes_per_thread == dword_bytes * 3 ||
                  bytes_per_thread == dword_bytes * 4);
#elif defined(__gfx942__)
    constexpr auto dword_bytes = 4;
    static_assert(bytes_per_thread == dword_bytes);
#else
    ignore = bytes_per_thread;
#endif

    const __amdgpu_buffer_rsrc_t src_resource =
        make_wave_buffer_resource_new(global_base_ptr, src_element_space_size);
    const index_t global_offset_bytes = is_valid ? global_offset * sizeof(T) : 0x80000000;

#if CK_HAS_ASYNCMARK
    // Use asyncmark so that waits on "normal" global memory don't get interleaved with the waits
    // needed for async DMAs to complete, since it's hard to get LLVM's alias analysis to do the
    // right thing without markers.
    __attribute__((address_space(3))) uint32_t* lds_ptr =
#ifndef CK_CODE_GEN_RTC
        reinterpret_cast<__attribute__((address_space(3))) uint32_t*>(
            reinterpret_cast<uintptr_t>(lds_base_ptr + lds_offset));
#else
        reinterpret_cast<__attribute__((address_space(3))) uint32_t*>(
            reinterpret_cast<size_t>(lds_base_ptr + lds_offset));
#endif
    __builtin_amdgcn_raw_ptr_buffer_load_async_lds(
        src_resource, lds_ptr, bytes_per_thread, global_offset_bytes, 0, 0, 0);
    asyncmark();
#elif CK_USE_AMD_LDS_DIRECT_LOAD_INLINE_ASM
    T* lds_ptr = lds_base_ptr + lds_offset;
#ifndef CK_CODE_GEN_RTC
    auto const lds_ptr_sgpr =
        __builtin_amdgcn_readfirstlane((reinterpret_cast<uintptr_t>(lds_ptr)));
#else
    auto const lds_ptr_sgpr = __builtin_amdgcn_readfirstlane((reinterpret_cast<size_t>(lds_ptr)));
#endif
    asm volatile("s_mov_b32 m0, %0; \n\t"
                 "buffer_load_dword %1, %2, 0 offen lds;\n\t" ::"s"(lds_ptr_sgpr),
                 "v"(global_offset_bytes),
                 "s"(src_resource)
                 : "memory");
#else
    // LDS pointer must be attributed with the LDS address space.
    __attribute__((address_space(3))) uint32_t* lds_ptr =
#ifndef CK_CODE_GEN_RTC
        reinterpret_cast<__attribute__((address_space(3))) uint32_t*>(
            reinterpret_cast<uintptr_t>(lds_base_ptr + lds_offset));
#else
        reinterpret_cast<__attribute__((address_space(3))) uint32_t*>(
            reinterpret_cast<size_t>(lds_base_ptr + lds_offset));
#endif

    llvm_amdgcn_raw_ptr_buffer_load_lds(
        src_resource, lds_ptr, bytes_per_thread, global_offset_bytes, 0, 0, 0);
#endif
}
#endif

template <typename T,
          index_t NumBytesPerThread,
          index_t static_dst_offset        = 0,
          bool is_uniform_src_ptr          = true,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_copy_to_lds_impl_raw(__attribute__((address_space(1))) const T* src_ptr,
                                               index_t src_offset,
                                               __attribute__((address_space(3))) T* dst_ptr)
{
    static_assert(NumBytesPerThread == 1 || NumBytesPerThread == 4 || NumBytesPerThread == 8 ||
                      NumBytesPerThread == 16,
                  "NumBytesPerThread must be 1, 4, 8, or 16");

    // ROCm 7.0.1 compiler flags unsupported builtins even though the function is never instantiated
    // for gfx9xx architectures
#if defined(__gfx125__)
#if CK_USE_AMD_LDS_DIRECT_LOAD_INLINE_ASM
    constexpr bool use_asm_path = is_uniform_src_ptr;
#else
    constexpr bool use_asm_path = false;
#endif

    if constexpr(NumBytesPerThread == 1)
    {
        if constexpr(use_asm_path)
        {
            asm volatile("global_load_async_to_lds_b8 %0, %1, %2, offset:%3\n\t" ::"v"(
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(dst_ptr))),
                         "v"(static_cast<uint32_t>((src_offset - static_dst_offset) * sizeof(T))),
                         "s"(reinterpret_cast<uint64_t>(src_ptr)),
                         "n"(static_cast<uint32_t>(static_dst_offset * sizeof(T)))
                         : "memory");
        }
        else
        {
            __attribute__((address_space(1))) char* cv_ptr =
                const_cast<__attribute__((address_space(1))) char*>(
                    reinterpret_cast<const __attribute__((address_space(1))) char*>(
                        src_ptr + src_offset - static_dst_offset));
            __attribute__((address_space(3))) char* lds_ptr =
                reinterpret_cast<__attribute__((address_space(3))) char*>(dst_ptr);
            __builtin_amdgcn_global_load_async_to_lds_b8(
                cv_ptr, lds_ptr, static_dst_offset * sizeof(T), static_cast<index_t>(coherence));
        }
        return;
    }

    if constexpr(NumBytesPerThread == 4)
    {
        if constexpr(use_asm_path)
        {
            asm volatile("global_load_async_to_lds_b32 %0, %1, %2, offset:%3\n\t" ::"v"(
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(dst_ptr))),
                         "v"(static_cast<uint32_t>((src_offset - static_dst_offset) * sizeof(T))),
                         "s"(reinterpret_cast<uint64_t>(src_ptr)),
                         "n"(static_cast<uint32_t>(static_dst_offset * sizeof(T)))
                         : "memory");
        }
        else
        {
            __attribute__((address_space(1))) int* cv_ptr =
                const_cast<__attribute__((address_space(1))) int*>(
                    reinterpret_cast<const __attribute__((address_space(1))) int*>(
                        src_ptr + src_offset - static_dst_offset));
            __attribute__((address_space(3))) int* lds_ptr =
                reinterpret_cast<__attribute__((address_space(3))) int*>(dst_ptr);
            __builtin_amdgcn_global_load_async_to_lds_b32(
                cv_ptr, lds_ptr, static_dst_offset * sizeof(T), static_cast<index_t>(coherence));
        }
        return;
    }

    if constexpr(NumBytesPerThread == 8)
    {
        if constexpr(use_asm_path)
        {
            asm volatile("global_load_async_to_lds_b64 %0, %1, %2, offset:%3\n\t" ::"v"(
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(dst_ptr))),
                         "v"(static_cast<uint32_t>((src_offset - static_dst_offset) * sizeof(T))),
                         "s"(reinterpret_cast<uint64_t>(src_ptr)),
                         "n"(static_cast<uint32_t>(static_dst_offset * sizeof(T)))
                         : "memory");
        }
        else
        {
            __attribute__((address_space(1))) int32x2_t* cv_ptr =
                const_cast<__attribute__((address_space(1))) int32x2_t*>(
                    reinterpret_cast<const __attribute__((address_space(1))) int32x2_t*>(
                        src_ptr + src_offset - static_dst_offset));
            __attribute__((address_space(3))) int32x2_t* lds_ptr =
                reinterpret_cast<__attribute__((address_space(3))) int32x2_t*>(dst_ptr);
            __builtin_amdgcn_global_load_async_to_lds_b64(
                cv_ptr, lds_ptr, static_dst_offset * sizeof(T), static_cast<index_t>(coherence));
        }
        return;
    }

    if constexpr(NumBytesPerThread == 16)
    {
        if constexpr(use_asm_path)
        {
            asm volatile("global_load_async_to_lds_b128 %0, %1, %2, offset:%3\n\t" ::"v"(
                             static_cast<uint32_t>(reinterpret_cast<uint64_t>(dst_ptr))),
                         "v"(static_cast<uint32_t>((src_offset - static_dst_offset) * sizeof(T))),
                         "s"(reinterpret_cast<uint64_t>(src_ptr)),
                         "n"(static_cast<uint32_t>(static_dst_offset * sizeof(T)))
                         : "memory");
        }
        else
        {
            __attribute__((address_space(1))) int32x4_t* cv_ptr =
                const_cast<__attribute__((address_space(1))) int32x4_t*>(
                    reinterpret_cast<const __attribute__((address_space(1))) int32x4_t*>(
                        src_ptr + src_offset - static_dst_offset));
            __attribute__((address_space(3))) int32x4_t* lds_ptr =
                reinterpret_cast<__attribute__((address_space(3))) int32x4_t*>(dst_ptr);
            __builtin_amdgcn_global_load_async_to_lds_b128(
                cv_ptr, lds_ptr, static_dst_offset * sizeof(T), static_cast<index_t>(coherence));
        }
        return;
    }
#else
    ignore = src_ptr;
    ignore = dst_ptr;
    ignore = src_offset;
#endif
}

template <typename T,
          index_t NumBytesPerThread,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_store_to_global_impl_raw(__attribute__((address_space(3)))
                                                   const T* src_ptr,
                                                   __attribute__((address_space(1))) T* dst_ptr)
{

    static_assert(NumBytesPerThread == 1 || NumBytesPerThread == 4 || NumBytesPerThread == 8 ||
                      NumBytesPerThread == 16,
                  "NumBytesPerThread must be 1, 4, 8, or 16");

    // ROCm 7.0.1 compiler flags unsupported builtins even though the function is never instantiated
    // for gfx9xx architectures
#if defined(__gfx125__)
    if constexpr(NumBytesPerThread == 1)
    {
        __attribute__((address_space(3))) char* lds_ptr =
            const_cast<__attribute__((address_space(3))) char*>(
                reinterpret_cast<const __attribute__((address_space(3))) char*>(src_ptr));
        __attribute__((address_space(1))) char* global_ptr =
            reinterpret_cast<__attribute__((address_space(1))) char*>(dst_ptr);
        __builtin_amdgcn_global_store_async_from_lds_b8(
            global_ptr, lds_ptr, 0, static_cast<index_t>(coherence));
        return;
    }

    if constexpr(NumBytesPerThread == 4)
    {
        __attribute__((address_space(3))) int* lds_ptr =
            const_cast<__attribute__((address_space(3))) int*>(
                reinterpret_cast<const __attribute__((address_space(3))) int*>(src_ptr));
        __attribute__((address_space(1))) int* global_ptr =
            reinterpret_cast<__attribute__((address_space(1))) int*>(dst_ptr);
        __builtin_amdgcn_global_store_async_from_lds_b32(
            global_ptr, lds_ptr, 0, static_cast<index_t>(coherence));
        return;
    }

    if constexpr(NumBytesPerThread == 8)
    {
        __attribute__((address_space(3))) int32x2_t* lds_ptr =
            const_cast<__attribute__((address_space(3))) int32x2_t*>(
                reinterpret_cast<const __attribute__((address_space(3))) int32x2_t*>(src_ptr));
        __attribute__((address_space(1))) int32x2_t* global_ptr =
            reinterpret_cast<__attribute__((address_space(1))) int32x2_t*>(dst_ptr);
        __builtin_amdgcn_global_store_async_from_lds_b64(
            global_ptr, lds_ptr, 0, static_cast<index_t>(coherence));
        return;
    }

    if constexpr(NumBytesPerThread == 16)
    {
        __attribute__((address_space(3))) int32x4_t* lds_ptr =
            const_cast<__attribute__((address_space(3))) int32x4_t*>(
                reinterpret_cast<const __attribute__((address_space(3))) int32x4_t*>(src_ptr));
        __attribute__((address_space(1))) int32x4_t* global_ptr =
            reinterpret_cast<__attribute__((address_space(1))) int32x4_t*>(dst_ptr);
        __builtin_amdgcn_global_store_async_from_lds_b128(
            global_ptr, lds_ptr, 0, static_cast<index_t>(coherence));
        return;
    }
#else
    ignore = src_ptr;
    ignore = dst_ptr;
#endif
}

template <typename T,
          index_t N,
          index_t static_dst_offset        = 0,
          bool is_uniform_src_ptr          = true,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_copy_to_lds_impl(__attribute__((address_space(1))) const T* src_ptr,
                                           index_t src_offfset,
                                           __attribute__((address_space(3))) T* dst_ptr)
{
#if defined(__gfx125__)
    // currently only support to b8, b32, b64, b128 when one async copy
    static_assert((is_same<T, double>::value && (N == 1 || N == 2)) ||
                      (is_same<T, float>::value && (N == 1 || N == 2 || N == 4)) ||
                      (is_same<T, int32_t>::value && (N == 1 || N == 2 || N == 4)) ||
                      (is_same<T, half_t>::value && (N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, bhalf_t>::value && (N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, f8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, bf8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, f4x2_pk_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, int8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, uint8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, f6x16_pk_t>::value && (N == 1 || N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, bf6x16_pk_t>::value && (N == 1 || N == 2 || N == 4 || N == 8)),
                  "wrong! not yet supported");

    amd_async_copy_to_lds_impl_raw<T,
                                   sizeof(T) * N,
                                   static_dst_offset,
                                   is_uniform_src_ptr,
                                   coherence>(src_ptr, src_offfset, dst_ptr);
#else
    ignore = src_ptr;
    ignore = dst_ptr;
    ignore = src_offfset;
#endif
    return;
}

template <typename T,
          index_t N,
          index_t static_dst_offset        = 0,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_store_to_global_impl(__attribute__((address_space(3))) const T* src_ptr,
                                               __attribute__((address_space(1))) T* dst_ptr)
{
#if defined(__gfx125__)
    // copy 8, 32, 64, or 128 bit per thread
    static_assert((is_same<T, double>::value && (N == 1 || N == 2)) ||
                      (is_same<T, float>::value && (N == 1 || N == 2 || N == 4)) ||
                      (is_same<T, int32_t>::value && (N == 1 || N == 2 || N == 4)) ||
                      (is_same<T, half_t>::value && (N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, bhalf_t>::value && (N == 2 || N == 4 || N == 8)) ||
                      (is_same<T, f8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, bf8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, int8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)) ||
                      (is_same<T, uint8_t>::value && (N == 1 || N == 4 || N == 8 || N == 16)),
                  "wrong! not implemented");

    amd_async_store_to_global_impl_raw<T, sizeof(T) * N, coherence>(src_ptr, dst_ptr);
#else
    ignore = src_ptr;
    ignore = dst_ptr;
#endif

    return;
}

template <typename T,
          index_t NumElemsPerThread,
          index_t static_dst_offset,
          bool is_uniform_src_ptr          = true,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_load_global_to_lds(const T* global_base_ptr,
                                             const index_t global_offset,
                                             T* lds_base_ptr,
                                             const index_t lds_offset,
                                             const bool is_src_valid)
{
    if(is_src_valid)
    {
        __attribute__((address_space(1))) const T* global_ptr =
            reinterpret_cast<__attribute__((address_space(1))) T*>(
                reinterpret_cast<uintptr_t>(global_base_ptr));
        __attribute__((address_space(3))) T* lds_ptr =
            reinterpret_cast<__attribute__((address_space(3))) T*>(
                reinterpret_cast<uintptr_t>(lds_base_ptr + lds_offset));
        amd_async_copy_to_lds_impl<T,
                                   NumElemsPerThread,
                                   static_dst_offset,
                                   is_uniform_src_ptr,
                                   coherence>(global_ptr, global_offset, lds_ptr);
    }
    else
    {
        using DstVecType = typename vector_type_maker<T, NumElemsPerThread>::type;
        DstVecType* lds_ptr =
            reinterpret_cast<DstVecType*>(lds_base_ptr + lds_offset + static_dst_offset);
        *lds_ptr = {};
    }
#if CK_HAS_ASYNCMARK
    asyncmark();
#endif
}

namespace async_load_detail {

// What the two async loads with oob checks (a per-lane bool or a wave lane mask for the validity)
// have in common: the vector type, the immediate offset of the instruction and the operands that
// are computed from the pointers.
template <typename T, index_t NumElemsPerThread, index_t static_dst_offset>
struct Setup
{
    static constexpr auto bytes_per_thread = sizeof(T) * NumElemsPerThread;
    using dst_vector_t = typename vector_type_maker_t<T, NumElemsPerThread>::type;

    // The offset of the instruction is 16 bit, so if the static_dst_offset is too large, it is
    // limited (in elements) and the rest is added to the LDS pointer
    static constexpr index_t offset_limit = 1 << 16; // 65536
    static constexpr uint32_t static_dst_offset_ =
        math::min(static_dst_offset, static_cast<index_t>(offset_limit / sizeof(T) - 1));
    // the immediate offset in bytes
    static constexpr uint32_t imm_offset = static_dst_offset_ * sizeof(T);

    struct Operands
    {
        uint32_t lds_address;    // VGPR: the LDS address of the thread
        uint32_t global_voffset; // VGPR: the offset in the global buffer, in bytes
        uint64_t global_address; // SGPR pair: the base of the global buffer
    };

    static __device__ Operands MakeOperands(const T* global_base_ptr,
                                            const index_t global_offset,
                                            T* lds_base_ptr,
                                            const index_t lds_offset)
    {
        __attribute__((address_space(1))) const T* global_ptr =
            reinterpret_cast<__attribute__((address_space(1))) T*>(
                reinterpret_cast<uintptr_t>(global_base_ptr));
        __attribute__((address_space(3))) T* lds_ptr =
            reinterpret_cast<__attribute__((address_space(3))) T*>(reinterpret_cast<uintptr_t>(
                lds_base_ptr + lds_offset + (static_dst_offset - static_dst_offset_)));
        return {static_cast<uint32_t>(reinterpret_cast<uint64_t>(lds_ptr)),
                static_cast<uint32_t>((global_offset - static_dst_offset_) * sizeof(T)),
                reinterpret_cast<uint64_t>(global_ptr)};
    }
};

} // namespace async_load_detail

// Inline assembly of the async loads with oob checks. Everything they use is an argument:
//   SUF: the access size suffix (b8, b32, ...), SAVE: the SGPR that keeps exec, OPS: the Operands,
//   IMM: the immediate offset (in bytes), ZERO: the value the lanes that are not valid store to LDS
//   and VALID: the validity (a VGPR flag, or a wave lane mask for the masked variant).
#define CK_ASYNC_LOAD_ASM(SUF, SAVE, OPS, IMM, VALID, ZERO)                   \
    asm volatile("s_mov_b32 %0, exec_lo\n\t"                                  \
                 "v_cmpx_le_u32  1, %5\n\t"                                   \
                 "global_load_async_to_lds_" SUF " %1, %2, %3, offset:%4\n\t" \
                 "s_not_b32 exec_lo, exec_lo\n\t"                             \
                 "ds_store_" SUF " %1 %6, offset:%4\n\t"                      \
                 "s_mov_b32 exec_lo %0"                                       \
                 : "=&s"(SAVE)                                                \
                 : "v"(OPS.lds_address),                                      \
                   "v"(OPS.global_voffset),                                   \
                   "s"(OPS.global_address),                                   \
                   "n"(IMM),                                                  \
                   "v"(static_cast<uint32_t>(VALID ? 1 : 0)),                 \
                   "v"(ZERO)                                                  \
                 : "memory", "scc")

#define CK_ASYNC_LOAD_MASKED_ASM(SUF, SAVE, OPS, IMM, VALID, ZERO)            \
    asm volatile("s_and_saveexec_b32 %0, %5\n\t"                              \
                 "global_load_async_to_lds_" SUF " %1, %2, %3, offset:%4\n\t" \
                 "s_and_not1_b32 exec_lo, %0, %5\n\t"                         \
                 "ds_store_" SUF " %1 %6, offset:%4\n\t"                      \
                 "s_mov_b32 exec_lo %0"                                       \
                 : "=&s"(SAVE)                                                \
                 : "v"(OPS.lds_address),                                      \
                   "v"(OPS.global_voffset),                                   \
                   "s"(OPS.global_address),                                   \
                   "n"(IMM),                                                  \
                   "s"(VALID),                                                \
                   "v"(ZERO)                                                  \
                 : "memory", "scc")

// Selects the assembly ASM by the number of bytes per thread (BYTES) and passes it the arguments
// that follow
#define CK_ASYNC_LOAD_BY_SIZE(BYTES, ASM, ...)                               \
    if constexpr(BYTES == 1)                                                 \
    {                                                                        \
        ASM("b8", __VA_ARGS__);                                              \
    }                                                                        \
    else if constexpr(BYTES == 4)                                            \
    {                                                                        \
        ASM("b32", __VA_ARGS__);                                             \
    }                                                                        \
    else if constexpr(BYTES == 8)                                            \
    {                                                                        \
        ASM("b64", __VA_ARGS__);                                             \
    }                                                                        \
    else if constexpr(BYTES == 16)                                           \
    {                                                                        \
        ASM("b128", __VA_ARGS__);                                            \
    }                                                                        \
    else                                                                     \
    {                                                                        \
        static_assert(BYTES == 1 || BYTES == 4 || BYTES == 8 || BYTES == 16, \
                      "bytes_per_thread must be 1, 4, 8, or 16");            \
    }

template <typename T,
          index_t NumElemsPerThread,
          index_t static_dst_offset,
          bool is_uniform_src_ptr          = true,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_load_global_to_lds_assembly(const T* global_base_ptr,
                                                      const index_t global_offset,
                                                      T* lds_base_ptr,
                                                      const index_t lds_offset,
                                                      const bool is_src_valid)
{
    // Full assembly implementation of async load global with oob checks
    // Set exec mask based on is_src_valid and then issue global_load_async_to_lds.
    // If lanes are not active, then instruction is not issued.
    // Then, flip the exec mask so lanes that were not active are storing 0 to LDS (ds_store).
    // Finally, restore the exec mask to its original state.
    // Notes:
    //  - this works correctly if all lanes are active right before the inline assembly which
    //    is the case for GEMM and convolution.
    //  - because on inline assembly for both global_load_async_to_lds and ds_store,
    //    we need to explicitly wait for both asynccnt and dscnt
    using setup = async_load_detail::Setup<T, NumElemsPerThread, static_dst_offset>;

    const auto operands =
        setup::MakeOperands(global_base_ptr, global_offset, lds_base_ptr, lds_offset);
    uint32_t save_exec;

    CK_ASYNC_LOAD_BY_SIZE(setup::bytes_per_thread,
                          CK_ASYNC_LOAD_ASM,
                          save_exec,
                          operands,
                          setup::imm_offset,
                          is_src_valid,
                          typename setup::dst_vector_t(0))
}

// Same as amd_async_load_global_to_lds_assembly, but the validity is passed as a wave lane mask
// (one bit per lane, e.g. from __builtin_amdgcn_ballot_w32) instead of a per-lane bool. This avoids
// materializing the validity as a VGPR flag and comparing it back to exec.
template <typename T,
          index_t NumElemsPerThread,
          index_t static_dst_offset,
          bool is_uniform_src_ptr          = true,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_load_global_to_lds_assembly_mask(const T* global_base_ptr,
                                                           const index_t global_offset,
                                                           T* lds_base_ptr,
                                                           const index_t lds_offset,
                                                           const uint32_t valid_mask)
{
    using setup = async_load_detail::Setup<T, NumElemsPerThread, static_dst_offset>;

    const auto operands =
        setup::MakeOperands(global_base_ptr, global_offset, lds_base_ptr, lds_offset);
    uint32_t save_exec;

    CK_ASYNC_LOAD_BY_SIZE(setup::bytes_per_thread,
                          CK_ASYNC_LOAD_MASKED_ASM,
                          save_exec,
                          operands,
                          setup::imm_offset,
                          valid_mask,
                          typename setup::dst_vector_t(0))
}
#undef CK_ASYNC_LOAD_MASKED_ASM
#undef CK_ASYNC_LOAD_ASM
#undef CK_ASYNC_LOAD_BY_SIZE

template <AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence,
          typename TdmDesc>
__device__ void amd_tensor_load_to_lds(const TdmDesc& tdm_desc)
{
#if defined(__gfx125__)
    __builtin_amdgcn_tensor_load_to_lds(bit_cast<uint32x4_t>(tdm_desc.g0),
                                        bit_cast<uint32x8_t>(tdm_desc.g1),
                                        bit_cast<uint32x4_t>(tdm_desc.g2),
                                        bit_cast<uint32x4_t>(tdm_desc.g3),
                                        bit_cast<uint32x8_t>(tdm_desc.g4),
                                        static_cast<index_t>(coherence));
#else
    ignore = tdm_desc;
#endif
}

template <typename T,
          index_t NumElemsPerThread,
          AmdBufferCoherenceEnum coherence = AmdBufferCoherenceEnum::DefaultCoherence>
__device__ void amd_async_store_lds_to_global(const T* lds_base_ptr,
                                              const index_t lds_offset,
                                              T* global_base_ptr,
                                              const index_t global_offset,
                                              const bool is_src_valid,
                                              const bool is_dst_valid)
{
    if(is_src_valid && is_dst_valid)
    {
        __attribute__((address_space(3))) const T* lds_ptr =
            reinterpret_cast<__attribute__((address_space(3))) T*>(
                reinterpret_cast<uintptr_t>(lds_base_ptr + lds_offset));
        __attribute__((address_space(1))) T* global_ptr =
            reinterpret_cast<__attribute__((address_space(1))) T*>(
                reinterpret_cast<uintptr_t>(global_base_ptr + global_offset));
        amd_async_store_to_global_impl<T, NumElemsPerThread, coherence>(lds_ptr, global_ptr);
    }
}

} // namespace ck
