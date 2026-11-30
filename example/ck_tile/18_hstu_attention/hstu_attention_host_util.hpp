
// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2025, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <iostream>
#include <sstream>
#include <stdexcept>

#include <ck_tile/host/hip_check_error.hpp>
#include "hstu_attention_config.hpp"
#include "hstu_attention_params.hpp"

#define HSTU_CHECK(COND, ERR)                  \
    if(!(COND))                                \
    {                                          \
        std::ostringstream ostr;               \
        ostr << "'" #COND "' failed: " << ERR; \
        throw std::runtime_error(ostr.str());  \
    }

// Cached per thread and device: the dispatch heuristics call this several times per launch.
static inline int get_number_of_cu()
{
    static thread_local int cached_device = -1;
    static thread_local int cached_cus    = 0;

    int device;

    HIP_CHECK_ERROR(hipGetDevice(&device));

    if(device != cached_device)
    {
        hipDeviceProp_t props;

        HIP_CHECK_ERROR(hipGetDeviceProperties(&props, device));

        cached_cus    = props.multiProcessorCount;
        cached_device = device;
    }
    return cached_cus;
}

// Parameters of the matrix-core instruction used to measure the peak FMA throughput of the
// target arch, selected at compile-time by the __hstu_gfx*__ macros of hstu_attention_config.hpp:
//   simds_per_cu     - number of SIMDs (with matrix core) in one CU
//   fmas_per_instr   - number of FMAs done by one instruction (M x N x K)
//   cycles_per_instr - number of cycles one instruction occupies the SIMD's matrix core
struct MfmaPeakSpec
{
    int simds_per_cu;
    int fmas_per_instr;
    int cycles_per_instr;
};

#if defined(__hstu_gfx125__)
// v_wmma_f32_16x16x32_{f16,bf16}: 16 x 16 x 32 FMAs in 8 cycles per SIMD32, 4 SIMDs per CU
inline constexpr MfmaPeakSpec kMfmaPeakSpec = {4, 16 * 16 * 32, 8};
#define HSTU_MFMA_PEAK_SPEC_AVAILABLE 1
#elif defined(__hstu_gfx95__)
// v_mfma_f32_16x16x32_f16: 16 x 16 x 32 FMAs in 16 cycles
inline constexpr MfmaPeakSpec kMfmaPeakSpec = {4, 16 * 16 * 32, 16};
#define HSTU_MFMA_PEAK_SPEC_AVAILABLE 1
#elif defined(__hstu_gfx94__)
// v_mfma_f32_16x16x16_f16: 16 x 16 x 16 FMAs in 16 cycles
inline constexpr MfmaPeakSpec kMfmaPeakSpec = {4, 16 * 16 * 16, 16};
#define HSTU_MFMA_PEAK_SPEC_AVAILABLE 1
#else
#define HSTU_MFMA_PEAK_SPEC_AVAILABLE 0
#endif

// Returns the theoretical peak fp16/bf16 matrix-core throughput of the current device in
// FLOPs per second (not TFLOPs), each FMA being counted as 2 FLOPs:
//   peak = num_cu * simds_per_cu * (fmas_per_instr / cycles_per_instr) * max_clock_hz * 2
// eg. gfx950: 256 * 4 * (16*16*32 / 16) * 2200e6 * 2 = 2.307e15 FLOPs/s
// Cached per thread and device; throws if no BUILD_HSTU_FOR_* arch macro is defined.
static inline double get_peak_flops_per_second()
{
#if HSTU_MFMA_PEAK_SPEC_AVAILABLE
    static thread_local int cached_device   = -1;
    static thread_local double cached_flops = 0.0;

    int device;

    HIP_CHECK_ERROR(hipGetDevice(&device));

    if(device != cached_device)
    {
        int num_cu    = 0;
        int clock_khz = 0; // max engine clock, in kHz

        HIP_CHECK_ERROR(
            hipDeviceGetAttribute(&num_cu, hipDeviceAttributeMultiprocessorCount, device));
        HIP_CHECK_ERROR(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeClockRate, device));

        constexpr double fmas_per_cu_per_cycle = static_cast<double>(kMfmaPeakSpec.simds_per_cu) *
                                                 kMfmaPeakSpec.fmas_per_instr /
                                                 kMfmaPeakSpec.cycles_per_instr;

        cached_flops  = num_cu * fmas_per_cu_per_cycle * (clock_khz * 1.0e3) * 2.0;
        cached_device = device;
    }
    return cached_flops;
#else
    HSTU_CHECK(false,
               "peak FLOPs unknown: build with one of BUILD_HSTU_FOR_GFX94/GFX95/GFX125 defined");
    return 0.0;
#endif
}

static inline bool is_almost_invariant_seqlen(HstuAttentionNoGroupFwdParams& param)
{
    float threshold = 0.7f;

    if(param.is_jagged)
    {
        bool res = (static_cast<float>(param.min_seqlen_q) / param.max_seqlen_q) > threshold;
        if(param.is_cross_attention)
            res = res &&
                  ((static_cast<float>(param.min_seqlen_kv) / param.max_seqlen_kv) > threshold);

        return res;
    }
    else
        return true;
};

static inline bool is_almost_invariant_seqlen(HstuAttentionGroupFwdParams& param)
{
    float threshold = 0.7f;

    bool res = (static_cast<float>(param.min_seqlen_q) / param.max_seqlen_q) > threshold;
    if(param.is_cross_attention)
        res = res && ((static_cast<float>(param.min_seqlen_kv) / param.max_seqlen_kv) > threshold);

    return res;
};

static inline bool is_almost_invariant_seqlen_q(HstuAttentionNoGroupFwdParams& param)
{
    float threshold = 0.7f;

    if(param.is_jagged)
    {
        bool res = (static_cast<float>(param.min_seqlen_q) / param.max_seqlen_q) > threshold;

        return res;
    }
    else
        return true;
};

static inline bool is_almost_invariant_seqlen_q(HstuAttentionGroupFwdParams& param)
{
    float threshold = 0.7f;

    bool res = (static_cast<float>(param.min_seqlen_q) / param.max_seqlen_q) > threshold;

    return res;
};

static inline bool is_almost_invariant_seqlen(HstuAttentionNoGroupBwdParams& param)
{
    float threshold = 0.7f;

    if(param.is_jagged)
    {
        bool res = (static_cast<float>(param.min_seqlen_q) / param.max_seqlen_q) > threshold;
        if(param.is_cross_attention)
            res = res &&
                  ((static_cast<float>(param.min_seqlen_kv) / param.max_seqlen_kv) > threshold);

        return res;
    }
    else
        return true;
};

static inline bool is_almost_invariant_seqlen(HstuAttentionGroupBwdParams& param)
{
    float threshold = 0.7f;

    bool res = (static_cast<float>(param.min_seqlen_q) / param.max_seqlen_q) > threshold;
    if(param.is_cross_attention)
        res = res && ((static_cast<float>(param.min_seqlen_kv) / param.max_seqlen_kv) > threshold);

    return res;
};
