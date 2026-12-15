// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"

namespace ck_tile {

// What turns the scores S = scale_s * Q K^T into the P of O = P V.
//
// SOFTMAX is attention as usual: P = softmax(S), row by row.
// The others are generalized dot-product attention (GDPA): P = act(S) elementwise, with no
// row max, no row sum and no normalization of O, so no LSE either. A masked or padded key
// contributes nothing (P = 0) whatever act(-inf) would be.
//   FAST_GELU: gelu with the tanh approximation, x * sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)),
//              which is 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) exactly
// A GDPA pipeline may take its activation at run time instead (kSelectableActivation): one of
// AttentionActivationId, a kernel argument, which may differ from head to head.
enum class BlockAttentionActivationEnum
{
    SOFTMAX   = 0,
    FAST_GELU = 1,
};

// The activations a pipeline takes at run time, x the scaled score:
//   RAW             x
//   GELU            0.5 x (1 + erf(x / sqrt(2))), erf as a tanh of a polynomial (see below)
//   GELU_APPROX     0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
//   FAST_GELU       GELU_APPROX
//   LEAKY_RELU      x >= 0 ? x : 0.01 x
//   RELU            max(x, 0)
//   FAST_GELU_BF16  GELU_APPROX with sqrt(2/pi) rounded to bf16 (0.796875)
//   SILU            x sigmoid(x)
//   FAST_SILU       SILU
//   HARDSWISH       x clamp(x + 3, 0, 6) / 6
//   RELU_SQUARE     max(x, 0)^2
// Each is 0 at 0.
enum class AttentionActivationId : int32_t
{
    RAW            = 0,
    GELU           = 1,
    GELU_APPROX    = 2,
    FAST_GELU      = 3,
    LEAKY_RELU     = 4,
    RELU           = 5,
    FAST_GELU_BF16 = 6,
    SILU           = 7,
    FAST_SILU      = 8,
    HARDSWISH      = 9,
    RELU_SQUARE    = 10,
};
inline constexpr int32_t kAttentionActivationIds = 11;

namespace detail {
// T::Activation where T has one (TileFmhaTraits, BlockFmhaPipelineProblem), softmax otherwise
template <typename T, typename = void>
inline constexpr auto fmha_activation_v = BlockAttentionActivationEnum::SOFTMAX;
template <typename T>
inline constexpr auto fmha_activation_v<T, std::void_t<decltype(T::Activation)>> = T::Activation;
} // namespace detail

// The pipelines mask a key out of GDPA with a score of 0 instead of zeroing P, which needs
// act(0) = 0: an activation states it here.
template <BlockAttentionActivationEnum>
inline constexpr bool attention_activation_zero_at_zero_v = false;
template <>
inline constexpr bool attention_activation_zero_at_zero_v<BlockAttentionActivationEnum::FAST_GELU> =
    true;

// What a pipeline needs to know of its activation, in one place:
// - is_softmax: softmax, or GDPA (P = act(scale_s * S), no row max/sum, no normalization of O);
// - masked_score: the score a masked or padded key gets, -inf for softmax and, for GDPA, 0,
//   which the activation maps to 0 (act(0) = 0, checked here), so P needs no check for it.
// GDPA's scores take no exp2, so a GDPA pipeline also tells the kernel to pass scale_s as is
// (kIgnoreFastExp2 = !is_softmax).
template <BlockAttentionActivationEnum Activation>
struct BlockAttentionActivationTraits
{
    static constexpr bool is_softmax = Activation == BlockAttentionActivationEnum::SOFTMAX;
    static_assert(is_softmax || attention_activation_zero_at_zero_v<Activation>,
                  "GDPA masks keys with a score of 0, so act(0) must be 0");
    static constexpr float masked_score = is_softmax ? -numeric<float>::infinity() : 0.f;
};

// The activation picked at run time, `id` (an AttentionActivationId; the wave's one value),
// over two equally long thread buffers of fp32. An id outside AttentionActivationId is RAW.
// Every activation has the one form
//   act(y) = out * w f(w),  w = in * y,
// with constants `in` and `out`, and an f that is one hardware instruction on a polynomial:
//   the tanh GELUs   in = cbrt(c0 0.044715)   f = 1 + tanh(w (w^2 + c0 / in))   out = 0.5 / in
//                    (c0: sqrt(2/pi), or 0.796875 for FAST_GELU_BF16)
//   GELU             in = 1 / sqrt(2)         f = 1 + tanh(w (k0 + k1 w^2 + k2 w^4))
//                                                                               out = sqrt(2) / 2
//                    (erf as the tanh of an odd polynomial: within 7e-5 of erf, 4e-5 of GELU)
//   SILU, FAST_SILU  in = 1 / 2               f = 1 + tanh(w)                   out = 1
//                    (x sigmoid(x) = (x / 2) (1 + tanh(x / 2)))
//   HARDSWISH        in = 1                   f = med3(w + 3, 0, 6)             out = 1 / 6
//   RELU_SQUARE      in = 1                   f = max(w, 0)                     out = 1
//   RELU, LEAKY_RELU, RAW                     in = 1, w f(w) = max(w, 0), max(w, 0.01 w), w
// So with x a score and y = scale x, a caller places the constants in one of three ways
// (attention_activation computes the rest):
// - a gemm operand of the scores scaled by in * scale, once: the scores are w, p = w f(w), and
//   `out` goes on the other gemm's operand;
// - or p = x f(w), and lead * scale on that gemm's output, lead = in * out;
// - or p = (lead scale x) f(w), the activation itself.
CK_TILE_DEVICE constexpr float attention_activation_in(int32_t id)
{
    switch(static_cast<AttentionActivationId>(id))
    {
    case AttentionActivationId::GELU: return 0.70710678118654752f;
    case AttentionActivationId::GELU_APPROX:
    case AttentionActivationId::FAST_GELU: return 0.32920349f;
    case AttentionActivationId::FAST_GELU_BF16: return 0.329064586f;
    case AttentionActivationId::SILU:
    case AttentionActivationId::FAST_SILU: return 0.5f;
    case AttentionActivationId::HARDSWISH:
    case AttentionActivationId::RELU_SQUARE:
    case AttentionActivationId::LEAKY_RELU:
    case AttentionActivationId::RELU:
    case AttentionActivationId::RAW:
    default: return 1.f;
    }
}
CK_TILE_DEVICE constexpr float attention_activation_out(int32_t id)
{
    switch(static_cast<AttentionActivationId>(id))
    {
    case AttentionActivationId::GELU: return 0.70710678118654752f;
    case AttentionActivationId::GELU_APPROX:
    case AttentionActivationId::FAST_GELU: return 1.51881743f;
    case AttentionActivationId::FAST_GELU_BF16: return 1.51945855f;
    case AttentionActivationId::HARDSWISH: return 1.f / 6;
    case AttentionActivationId::SILU:
    case AttentionActivationId::FAST_SILU:
    case AttentionActivationId::RELU_SQUARE:
    case AttentionActivationId::LEAKY_RELU:
    case AttentionActivationId::RELU:
    case AttentionActivationId::RAW:
    default: return 1.f;
    }
}
// (in * out)
CK_TILE_DEVICE constexpr float attention_activation_lead(int32_t id)
{
    switch(static_cast<AttentionActivationId>(id))
    {
    case AttentionActivationId::GELU:
    case AttentionActivationId::GELU_APPROX:
    case AttentionActivationId::FAST_GELU:
    case AttentionActivationId::FAST_GELU_BF16:
    case AttentionActivationId::SILU:
    case AttentionActivationId::FAST_SILU: return 0.5f;
    case AttentionActivationId::HARDSWISH: return 1.f / 6;
    case AttentionActivationId::RELU_SQUARE:
    case AttentionActivationId::LEAKY_RELU:
    case AttentionActivationId::RELU:
    case AttentionActivationId::RAW:
    default: return 1.f;
    }
}
// p[i] = l f(w) for the score x = s[i]:
//   w = in * scale * x, or x itself with `scaled` (the scores came out scaled);
//   l = lead * x with `led` (lead: the caller's, see above), else x.
// The activations on a tanh take two scores a packed operation, in three passes (on gfx125: no
// hardware tanh waits on its own input or feeds the next instruction), `in` and the scale
// within the polynomial's coefficients.
template <typename SBuf, typename PBuf>
CK_TILE_DEVICE void attention_activation(
    const SBuf& s, PBuf& p, int32_t id, float scale, float lead, bool scaled, bool led)
{
    constexpr index_t kN = SBuf::size();
    static_assert(PBuf::size() == kN && kN % 2 == 0);
    const float in = attention_activation_in(id);
    // An element at a time, each settled before the next is begun: the buffers are a wave's
    // whole tile, and the elements' intermediate values all at once would not fit in the
    // registers beside it.
    const auto settled = [](float x) {
#if defined(__gfx125__)
        __asm__ volatile("" : "+v"(x));
#endif
        return x;
    };
    // p = l (1 + tanh(w (k0 + k1 w^2 [+ k2 w^4]))); w^2 at most w2_max where there is a k2 (the
    // polynomial is the fit's up to there, and the tanh is 1 from there on)
    const auto on_tanh = [&](float k0, float k1, float k2, float w2_max) {
        const bool quartic = k2 != 0.f;
        // (the polynomial in x: w = in * scale * x)
        const float s1 = scaled ? 1.f : scale;
        const float i1 = scaled ? 1.f : in;
        const float c0 = (k0 * i1) * s1;
        const float c1 = (k1 * i1 * i1 * i1) * s1 * s1 * s1;
        const float c2 = (k2 * i1 * i1 * i1 * i1 * i1) * s1 * s1 * s1 * s1 * s1;
        const float q1 = w2_max / ((i1 * i1) * s1 * s1);
#if defined(__gfx125__)
        const fp32x2_t a0 = {c0, c0};
        const fp32x2_t a1 = {c1, c1};
        const fp32x2_t a2 = {c2, c2};
        const fp32x2_t h  = {lead, lead};
        if(quartic)
        {
            // (a pass a step, so that no more of the constants are in registers at once than
            // the other polynomials have)
            static_for<0, kN, 1>{}([&](auto i) { p(i) = __builtin_fminf(s[i] * s[i], q1); });
            static_for<0, kN / 2, 1>{}([&](auto i) {
                const fp32x2_t q       = {p[number<2 * i>{}], p[number<2 * i + 1>{}]};
                const fp32x2_t r       = (a2 * q + a1) * q;
                p(number<2 * i>{})     = r[0];
                p(number<2 * i + 1>{}) = r[1];
            });
            static_for<0, kN / 2, 1>{}([&](auto i) {
                const fp32x2_t x       = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
                const fp32x2_t r       = {p[number<2 * i>{}], p[number<2 * i + 1>{}]};
                const fp32x2_t u       = x * (r + a0);
                p(number<2 * i>{})     = u[0];
                p(number<2 * i + 1>{}) = u[1];
            });
        }
        else
            static_for<0, kN / 2, 1>{}([&](auto i) {
                const fp32x2_t x       = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
                const fp32x2_t u       = x * (a1 * (x * x) + a0);
                p(number<2 * i>{})     = u[0];
                p(number<2 * i + 1>{}) = u[1];
            });
        static_for<0, kN, 1>{}([&](auto i) { p(i) = __builtin_amdgcn_tanhf(p[i]); });
        static_for<0, kN / 2, 1>{}([&](auto i) {
            fp32x2_t x = {s[number<2 * i>{}], s[number<2 * i + 1>{}]};
            if(led)
                x = x * h;
            const fp32x2_t t       = {p[number<2 * i>{}], p[number<2 * i + 1>{}]};
            const fp32x2_t y       = x * t + x;
            p(number<2 * i>{})     = y[0];
            p(number<2 * i + 1>{}) = y[1];
        });
#else
        static_for<0, kN, 1>{}([&](auto i) {
            const float x = s[i];
            const float q = quartic ? __builtin_fminf(x * x, q1) : x * x;
            p(i)          = (led ? x * lead : x) * (1.f + tanhf(x * ((c2 * q + c1) * q + c0)));
        });
#endif
    };
    // g(x, w, l): an element at a time
    const float in_scale = in * scale;
    const auto each      = [&](const auto& g) {
        static_for<0, kN, 1>{}([&](auto i) {
            const float x = s[i];
            p(i)          = settled(g(x, scaled ? x : x * in_scale, led ? x * lead : x));
        });
    };
    // h(x) = x f(w) where that is a max or a min of x and other(x) (w and x of one sign, or of
    // opposite ones), then the lead. On gfx125 the two are one instruction, the median of x,
    // other(x) and a bound at +inf or -inf: which one is the bound's sign, not a branch or a
    // select an element.
    const bool same_sign = scaled || in_scale >= 0.f;
    const auto on_x      = [&](const auto& other) {
#if defined(__gfx125__)
        const float bound = same_sign ? __builtin_inff() : -__builtin_inff();
#endif
        static_for<0, kN, 1>{}([&](auto i) {
            const float x = s[i];
#if defined(__gfx125__)
            const float r = __builtin_amdgcn_fmed3f(x, other(x), bound);
#else
            const float r = same_sign ? __builtin_fmaxf(x, other(x)) : __builtin_fminf(x, other(x));
#endif
            p(i) = settled(led ? r * lead : r);
        });
    };
    switch(static_cast<AttentionActivationId>(id))
    {
    case AttentionActivationId::GELU:
        on_tanh(1.12799253f, 0.104445261f, -0.00192735746f, 27.f);
        break;
    case AttentionActivationId::GELU_APPROX:
    case AttentionActivationId::FAST_GELU: on_tanh(2.42368195f, 1.f, 0.f, 0.f); break;
    case AttentionActivationId::FAST_GELU_BF16: on_tanh(2.42163707f, 1.f, 0.f, 0.f); break;
    case AttentionActivationId::SILU:
    case AttentionActivationId::FAST_SILU: on_tanh(1.f, 0.f, 0.f, 0.f); break;
    case AttentionActivationId::LEAKY_RELU: on_x([](float x) { return 0.01f * x; }); break;
    case AttentionActivationId::RELU: on_x([](float) { return 0.f; }); break;
    case AttentionActivationId::HARDSWISH:
        each([](float, float w, float l) {
#if defined(__gfx125__)
            return l * __builtin_amdgcn_fmed3f(w + 3.f, 0.f, 6.f);
#else
            const float t = w + 3.f;
            return l * (t < 0.f ? 0.f : (t > 6.f ? 6.f : t));
#endif
        });
        break;
    case AttentionActivationId::RELU_SQUARE:
        each([](float, float w, float l) { return l * __builtin_fmaxf(w, 0.f); });
        break;
    case AttentionActivationId::RAW:
    default: each([](float, float, float l) { return l; }); break;
    }
}

} // namespace ck_tile
