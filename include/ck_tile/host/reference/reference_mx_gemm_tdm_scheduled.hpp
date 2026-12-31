// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "ck_tile/core.hpp"
#include "ck_tile/host/mx_processing.hpp"

/**
 * @file
 * Reference of MxGemmPipelineAgBgCrCompTDMScheduled: bit-exact element codecs, the output
 * rounding of its epilogue and a reference GEMM over its K-major scales (mx_scale_to_kmajor in
 * host/mx_processing.hpp), with the sparse check inputs whose E it computes bit for bit
 * (make_sparse_inputs).
 *
 * Elements. A and B rows are K-contiguous bytes: FP4 two per byte (K even in the low nibble), FP6
 * E2M3 four in three bytes (value k at bits 6k..6k+5 of the row, LSB first, as pk_fp6x16_t packs
 * 16 values in 12 bytes), FP8 E4M3 (OCP, no infinity) and BF8 E5M2 one per byte. C and D are
 * row-major in the output type.
 * The decoders follow the hardware encodings, including E8M0 0x00 (2^-127) and BF8 infinities,
 * which type_convert decodes differently. FP6 codes go through pk_fp6x16_t's E2M3 decoder, as in
 * reference_mx_gemm.
 */

namespace ck_tile {

namespace mx_tdm_scheduled {

CK_TILE_HOST float e8m0_to_float(uint8_t e)
{
    if(e == 0xFF)
        return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

CK_TILE_HOST float fp4_e2m1_to_float(uint8_t nibble)
{
    static constexpr float kValues[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v                     = kValues[nibble & 7];
    return (nibble & 8) ? -v : v;
}

CK_TILE_HOST float fp8_e4m3_to_float(uint8_t b)
{
    const int exp  = (b >> 3) & 0xF;
    const int mant = b & 7;
    if(exp == 0xF && mant == 7)
        return std::numeric_limits<float>::quiet_NaN();
    const float v = exp == 0 ? std::ldexp(static_cast<float>(mant), -9)
                             : std::ldexp(1.0f + mant / 8.0f, exp - 7);
    return (b & 0x80) ? -v : v;
}

CK_TILE_HOST float bf8_e5m2_to_float(uint8_t b)
{
    const int exp  = (b >> 2) & 0x1F;
    const int mant = b & 3;
    float v        = 0.0f;
    if(exp == 0x1F)
        v = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else
        v = exp == 0 ? std::ldexp(static_cast<float>(mant), -16)
                     : std::ldexp(1.0f + mant / 4.0f, exp - 15);
    return (b & 0x80) ? -v : v;
}

/// Element k of a K-contiguous A or B row of T (pk_fp4_t, pk_fp6x16_t, fp8_t or bf8_t).
template <typename T>
CK_TILE_HOST float decode_element(const uint8_t* row, long_index_t k)
{
    if constexpr(std::is_same_v<T, pk_fp4_t>)
        return fp4_e2m1_to_float((row[k / 2] >> (4 * (k % 2))) & 0xF);
    else if constexpr(std::is_same_v<T, pk_fp6x16_t>)
    {
        // Bits 6k..6k+5 of the row; a code starting at bit 4 or 6 of a byte ends in the next byte.
        const long_index_t bit = 6 * k;
        const uint8_t* p       = row + bit / 8;
        const unsigned shift   = static_cast<unsigned>(bit % 8);
        const unsigned lo      = p[0];
        const unsigned bits    = shift > 2 ? lo | (static_cast<unsigned>(p[1]) << 8) : lo;
        return pk_fp6x16_t::fp6_e2m3_to_float(static_cast<int32_t>((bits >> shift) & 0x3F));
    }
    else if constexpr(std::is_same_v<T, fp8_t>)
        return fp8_e4m3_to_float(row[k]);
    else
    {
        static_assert(std::is_same_v<T, bf8_t>, "decode_element: A and B are fp4, fp6, fp8 or bf8");
        return bf8_e5m2_to_float(row[k]);
    }
}

/// Sets element k of a K-contiguous A or B row of T to `code` (its low 4, 6 or 8 bits), leaving
/// the other bits of the row as they are: the layout decode_element reads.
template <typename T>
CK_TILE_HOST void set_element_code(uint8_t* row, long_index_t k, uint8_t code)
{
    if constexpr(std::is_same_v<T, pk_fp4_t>)
    {
        const unsigned shift = 4 * static_cast<unsigned>(k % 2);
        row[k / 2] =
            static_cast<uint8_t>((row[k / 2] & ~(0xFu << shift)) | ((code & 0xFu) << shift));
    }
    else if constexpr(std::is_same_v<T, pk_fp6x16_t>)
    {
        // Bits 6k..6k+5 of the row; a code starting at bit 4 or 6 of a byte ends in the next byte.
        const long_index_t bit = 6 * k;
        uint8_t* p             = row + bit / 8;
        const unsigned shift   = static_cast<unsigned>(bit % 8);
        const unsigned mask    = 0x3Fu << shift;
        const unsigned bits    = (code & 0x3Fu) << shift;
        p[0]                   = static_cast<uint8_t>((p[0] & ~mask) | bits);
        if(shift > 2)
            p[1] = static_cast<uint8_t>((p[1] & ~(mask >> 8)) | (bits >> 8));
    }
    else
    {
        // Protects the one-byte store: only FP8 and BF8 hold one K value per byte. Any other T (a
        // BF6 pack, a 16-bit type) would get rows of the wrong layout without an error.
        static_assert(std::is_same_v<T, fp8_t> || std::is_same_v<T, bf8_t>,
                      "set_element_code: A and B are fp4, fp6, fp8 or bf8");
        row[k] = code;
    }
}

/// Bytes of an A or B row of K elements of T, rounded up to a whole byte, at sizeof(T) * 8 /
/// PackedSize bits per value. Where K * bits is a whole number of bytes (every K the MX TDM
/// pipelines take) it is mx_tdm::k_bytes (mx_gemm_tdm_problem.hpp).
template <typename T>
CK_TILE_HOST long_index_t row_bytes(long_index_t K)
{
    constexpr long_index_t packed = numeric_traits<remove_cvref_t<T>>::PackedSize;
    // Protects the bit count: sizeof(T) must hold PackedSize values of a whole number of bits,
    // else the row is sized at a truncated bits per value.
    static_assert(static_cast<long_index_t>(sizeof(T)) * 8 % packed == 0,
                  "row_bytes: sizeof(T) * 8 must be a multiple of PackedSize");
    constexpr long_index_t bits = static_cast<long_index_t>(sizeof(T)) * 8 / packed;
    return (K * bits + 7) / 8;
}

CK_TILE_HOST uint32_t float_bits(float x)
{
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

CK_TILE_HOST float bits_float(uint32_t u)
{
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

/// The epilogue's FP8 saturation: +-inf to NaN, NaN kept, finite values clamped to +-448
/// (fma(v, 0, v) then llvm.maximum / llvm.minimum).
CK_TILE_HOST float saturate_fp8(float v)
{
    v = std::fma(v, 0.0f, v);
    if(std::isnan(v))
        return v;
    return v < -448.0f ? -448.0f : (v > 448.0f ? 448.0f : v);
}

/// f32 to FP8 E4M3 (OCP) bits, round to nearest even; |v| must not round past 448 (saturate
/// first). NaN becomes 0x7F with v's sign.
CK_TILE_HOST uint8_t float_to_fp8_e4m3_rne(float v)
{
    const uint8_t sign = std::signbit(v) ? 0x80 : 0;
    if(std::isnan(v))
        return sign | 0x7F;
    const double a = std::fabs(static_cast<double>(v));
    if(a < std::ldexp(1.0, -6))
        return sign | static_cast<uint8_t>(std::nearbyint(a / std::ldexp(1.0, -9)));
    int e    = std::ilogb(a);
    double q = std::nearbyint((a / std::ldexp(1.0, e) - 1.0) * 8.0);
    if(q == 8.0)
    {
        q = 0.0;
        ++e;
    }
    if(e > 8 || (e == 8 && q > 6.0))
        throw std::domain_error("float_to_fp8_e4m3_rne: " + std::to_string(v) + " past 448");
    return sign | static_cast<uint8_t>(((e + 7) << 3) | static_cast<int>(q));
}

/// f32 to f16 bits, round to nearest even (fptrunc): overflow to inf, NaN quieted.
CK_TILE_HOST uint16_t float_to_fp16_rne(float v)
{
    const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    if(std::isnan(v))
        return sign | 0x7E00 | static_cast<uint16_t>((float_bits(v) >> 13) & 0x1FF);
    const double a = std::fabs(static_cast<double>(v));
    if(std::isinf(v) || a >= 65520.0)
        return sign | 0x7C00;
    if(a < std::ldexp(1.0, -14))
        return sign | static_cast<uint16_t>(std::nearbyint(a / std::ldexp(1.0, -24)));
    int e    = std::ilogb(a);
    double q = std::nearbyint((a / std::ldexp(1.0, e) - 1.0) * 1024.0);
    if(q == 1024.0)
    {
        q = 0.0;
        ++e;
    }
    return sign | static_cast<uint16_t>(((e + 15) << 10) | static_cast<int>(q));
}

/// f32 to bf16 bits, round to nearest even (fptrunc): NaN quieted.
CK_TILE_HOST uint16_t float_to_bf16_rne(float v)
{
    const uint32_t u = float_bits(v);
    if(std::isnan(v))
        return static_cast<uint16_t>((u >> 16) | 0x40);
    return static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

CK_TILE_HOST float fp16_bits_to_float(uint16_t h)
{
    const int exp  = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    float v        = 0.0f;
    if(exp == 0x1F)
        v = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else
        v = exp == 0 ? std::ldexp(static_cast<float>(mant), -24)
                     : std::ldexp(1.0f + mant / 1024.0f, exp - 15);
    return (h & 0x8000) ? -v : v;
}

CK_TILE_HOST float bf16_bits_to_float(uint16_t h)
{
    return bits_float(static_cast<uint32_t>(h) << 16);
}

/// Bytes of one C or D element of O (fp8_t, half_t or bf16_t).
template <typename O>
CK_TILE_HOST constexpr index_t out_bytes()
{
    return std::is_same_v<O, fp8_t> ? 1 : 2;
}

/// C or D element i of `data`, of O, as f32.
template <typename O>
CK_TILE_HOST float load_out(const void* data, std::size_t i)
{
    if constexpr(std::is_same_v<O, fp8_t>)
        return fp8_e4m3_to_float(static_cast<const uint8_t*>(data)[i]);
    const uint16_t h = static_cast<const uint16_t*>(data)[i];
    return std::is_same_v<O, half_t> ? fp16_bits_to_float(h) : bf16_bits_to_float(h);
}

/// The epilogue's conversion of a final f32 value (FP8 saturated first) into element i of `data`,
/// of O.
template <typename O>
CK_TILE_HOST void store_out(void* data, std::size_t i, float v)
{
    if constexpr(std::is_same_v<O, fp8_t>)
        static_cast<uint8_t*>(data)[i] = float_to_fp8_e4m3_rne(saturate_fp8(v));
    else if constexpr(std::is_same_v<O, half_t>)
        static_cast<uint16_t*>(data)[i] = float_to_fp16_rne(v);
    else
    {
        static_assert(std::is_same_v<O, bf16_t>, "store_out: E is fp8, fp16 or bf16");
        static_cast<uint16_t*>(data)[i] = float_to_bf16_rne(v);
    }
}

/// A and B rows of row_bytes<T>(K) bytes and their K-major E8M0 scales (mx_scale_to_kmajor).
struct HostInputs
{
    std::vector<uint8_t> a;       // M rows
    std::vector<uint8_t> b;       // N rows
    std::vector<uint8_t> a_scale; // K-major
    std::vector<uint8_t> b_scale; // K-major
};

/// The E8M0 exponent offset of each operand's scales in the sparse check: alpha 2^-6.
inline constexpr int kSparseScaleShift = -3;

namespace detail {

/// The K steps of K that the sparse check fills, in increasing order.
CK_TILE_HOST std::vector<long_index_t>
sparse_steps(long_index_t K, index_t tile_k, std::mt19937& rng)
{
    const long_index_t steps     = integer_divide_ceil(K, kScaleStepK);
    const long_index_t per_tile  = tile_k / kScaleStepK;
    const long_index_t last_tile = (steps - 1) / per_tile * per_tile;
    std::set<long_index_t> chosen;
    for(long_index_t s :
        {long_index_t{0}, steps - 1, per_tile - 1, per_tile, last_tile - 1, last_tile})
        if(s >= 0 && s < steps)
            chosen.insert(s);
    std::vector<long_index_t> rest;
    for(long_index_t s = 0; s < steps; ++s)
        if(!chosen.count(s))
            rest.push_back(s);
    std::shuffle(rest.begin(), rest.end(), rng);
    for(std::size_t i = 0; chosen.size() < 12 && i < rest.size(); ++i)
        chosen.insert(rest[i]);
    return {chosen.begin(), chosen.end()};
}

/// A code of T for the sparse check (see make_sparse_inputs).
template <typename T>
CK_TILE_HOST uint8_t sparse_code(std::mt19937& rng)
{
    if constexpr(std::is_same_v<T, pk_fp4_t>)
        return static_cast<uint8_t>(rng() % 16);
    if constexpr(std::is_same_v<T, pk_fp6x16_t>)
    {
        // Exponent field 0 to 2 with any mantissa and sign: the 48 codes of magnitude below 4.
        const int magnitude = static_cast<int>(rng() % 24);
        const int sign      = static_cast<int>(rng() % 2);
        return static_cast<uint8_t>((sign << 5) | magnitude);
    }
    const int bits     = std::is_same_v<T, fp8_t> ? 3 : 2;
    const int bias     = std::is_same_v<T, fp8_t> ? 7 : 15;
    const int mantissa = static_cast<int>(rng() % (1u << bits));
    const int exponent = bias - static_cast<int>(rng() % 2); // 2^0 or 2^-1
    const int sign     = static_cast<int>(rng() % 2);
    return static_cast<uint8_t>((sign << 7) | (exponent << bits) | mantissa);
}

} // namespace detail

/**
 * The sparse check inputs of M x N x K with A and B types A and B (pk_fp4_t, pk_fp6x16_t, fp8_t
 * or bf8_t), for a pipeline of K tile tile_k, their scales scale_shift above E8M0's bias.
 *
 * A and B are nonzero only in a few K steps of 128 (the first and last, both sides of the first
 * and last tile boundaries, then random ones up to 12); FP4 all 16 codes with E8M0 2^-2..2^1; FP6
 * the 48 codes of magnitude below 4 (exponent field 0 to 2) and 8-bit +-(1 + m / 2^bits) * 2^e,
 * e in {-1, 0}, both with E8M0 2^-1..2^0. An alpha of 2^-6 is folded into the scales, 2^-3 on
 * each operand (kSparseScaleShift), which keeps E in FP8 range. Every FP32 partial sum is exact,
 * so E is checked bit for bit at any K, and at any scale shift that keeps the sums finite and
 * normal.
 */
template <typename A, typename B>
CK_TILE_HOST HostInputs make_sparse_inputs(index_t M,
                                           index_t N,
                                           long_index_t K,
                                           index_t tile_k,
                                           int scale_shift = kSparseScaleShift,
                                           uint32_t seed   = 0x5BA6)
{
    // Protects the scale draws below, which take A's range for both operands: FP4 pairs only
    // with FP4, as the pipeline's DtypeWidth rule requires.
    static_assert(std::is_same_v<A, pk_fp4_t> == std::is_same_v<B, pk_fp4_t>,
                  "make_sparse_inputs: FP4 pairs only with FP4");
    constexpr bool fp4 = std::is_same_v<A, pk_fp4_t>;
    if(K < 0 || tile_k < kScaleStepK || tile_k % kScaleStepK != 0)
        throw std::invalid_argument(
            "make_sparse_inputs: K " + std::to_string(K) + ", tile_k " + std::to_string(tile_k) +
            ": needs K >= 0 and tile_k a positive multiple of " + std::to_string(kScaleStepK));
    if(scale_shift + (fp4 ? 125 : 126) < 0 || scale_shift + (fp4 ? 128 : 127) > 254)
        throw std::invalid_argument("make_sparse_inputs: scale_shift " +
                                    std::to_string(scale_shift) +
                                    " puts the E8M0 scales outside 0..254");
    std::mt19937 rng(seed);
    const auto steps = detail::sparse_steps(K, tile_k, rng);
    HostInputs in;
    auto operand = [&](auto type, index_t rows) {
        using T                 = decltype(type);
        const long_index_t size = row_bytes<T>(K);
        std::vector<uint8_t> data(static_cast<std::size_t>(rows) * size, 0);
        for(index_t r = 0; r < rows; ++r)
            for(long_index_t s : steps)
                for(long_index_t k = s * kScaleStepK; k < std::min(K, (s + 1) * kScaleStepK); ++k)
                    set_element_code<T>(data.data() + r * size, k, detail::sparse_code<T>(rng));
        return data;
    };
    in.a                      = operand(A{}, M);
    in.b                      = operand(B{}, N);
    const long_index_t groups = integer_divide_ceil(K, kScaleGroupK);
    auto scales               = [&](index_t rows) {
        std::vector<uint8_t> natural(static_cast<std::size_t>(rows) * groups);
        for(auto& x : natural)
        {
            const int exponent =
                fp4 ? 125 + static_cast<int>(rng() % 4) : 126 + static_cast<int>(rng() % 2);
            x = static_cast<uint8_t>(scale_shift + exponent);
        }
        return mx_scale_to_kmajor(natural.data(), rows, K, groups);
    };
    in.a_scale = scales(M);
    in.b_scale = scales(N);
    return in;
}

} // namespace mx_tdm_scheduled

/**
 * @brief E = A @ B^T with K-major scales, as MxGemmPipelineAgBgCrCompTDMScheduled.
 *
 * The products are summed in double and rounded once to f32; with inputs whose f32 sums are
 * exact in any order (make_sparse_inputs) this is the kernel's accumulator bit for bit.
 * Then the output rounding (FP8 saturating).
 *
 * ADataType and BDataType are pk_fp4_t, pk_fp6x16_t, fp8_t or bf8_t, ODataType fp8_t, half_t or
 * bf16_t.
 * A and B are M (N) rows of row_bytes<T>(K) bytes, lda (ldb) bytes apart; the scales are
 * K-major (mx_scale_to_kmajor); E is row-major M x N in the output type, lde elements apart.
 * With `rows` set only those num_rows rows of E are computed, stored compactly: e's row i is
 * row rows[i] of E.
 */
template <typename ADataType, typename BDataType, typename ODataType>
CK_TILE_HOST void reference_mx_gemm_tdm_scheduled(const uint8_t* a,
                                                  long_index_t lda,
                                                  const uint8_t* b,
                                                  long_index_t ldb,
                                                  const uint8_t* a_scale,
                                                  const uint8_t* b_scale,
                                                  void* e,
                                                  long_index_t lde,
                                                  index_t M,
                                                  index_t N,
                                                  long_index_t K,
                                                  unsigned threads    = 0,
                                                  const index_t* rows = nullptr,
                                                  index_t num_rows    = 0)
{
    const index_t out_rows = rows ? num_rows : M;
    auto scale             = [](const uint8_t* s, index_t extent, index_t r, long_index_t k) {
        return mx_tdm_scheduled::e8m0_to_float(
            s[((k / mx_tdm_scheduled::kScaleStepK) * extent + r) * 4 +
              (k % mx_tdm_scheduled::kScaleStepK) / mx_tdm_scheduled::kScaleGroupK]);
    };
    auto row = [&](index_t i) {
        const index_t m = rows ? rows[i] : i;
        for(index_t n = 0; n < N; ++n)
        {
            double sum = 0.0;
            for(long_index_t k = 0; k < K; ++k)
            {
                const double x = static_cast<double>(
                                     mx_tdm_scheduled::decode_element<ADataType>(a + m * lda, k)) *
                                 scale(a_scale, M, m, k);
                const double y = static_cast<double>(
                                     mx_tdm_scheduled::decode_element<BDataType>(b + n * ldb, k)) *
                                 scale(b_scale, N, n, k);
                sum += x * y;
            }
            mx_tdm_scheduled::store_out<ODataType>(
                e, static_cast<std::size_t>(i) * lde + n, static_cast<float>(sum));
        }
    };
    if(threads == 0)
        threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::min<unsigned>(threads, static_cast<unsigned>(std::max<index_t>(out_rows, 1)));
    std::vector<std::thread> pool;
    for(unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            for(index_t i = static_cast<index_t>(t); i < out_rows;
                i += static_cast<index_t>(threads))
                row(i);
        });
    for(auto& th : pool)
        th.join();
}

} // namespace ck_tile
