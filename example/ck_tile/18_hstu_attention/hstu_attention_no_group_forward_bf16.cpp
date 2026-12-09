// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2025, Advanced Micro Devices, Inc. All rights reserved.

#include <stdexcept>

#include "hstu_attention_bool_switch.hpp"
#include "hstu_attention_hdim_switch.hpp"

#include "instances/hstu_attention_batched_forward_bf16_instances_ref.hpp"
#include "instances/hstu_attention_jagged_forward_bf16_instances_ref.hpp"

void hstu_attention_no_group_forward_bf16(HstuAttentionNoGroupFwdParams& param, hipStream_t stream)
{
    const bool use_causal = param.use_causal;
    bool store_lse        = (param.use_softmax && param.is_training);
    bool has_dropout      = (param.p_drop > 0.0f);

    // With softmax, dropout only makes sense in training, so kHasDropout implies kStoreLSE
    // and the (kUseSoftmax, !kStoreLSE, kHasDropout) instances are not generated
    if(param.use_softmax && has_dropout && !store_lse)
        throw std::invalid_argument(
            "hstu forward: dropout (p_drop > 0) with softmax requires is_training == true");

    constexpr bool kHasBias = false;
    BOOL_SWITCH_3(
        use_causal, kUseCausal, param.use_softmax, kUseSoftmax, has_dropout, kHasDropout, [&] {
            HDIM_SWITCH(param.hdim_qk, param.hdim_v, MaxK, [&] {
                BOOL_SWITCH(store_lse, kStoreLSE, [&] {
                    if constexpr((kUseSoftmax || !kStoreLSE) &&
                                 !(kUseSoftmax && kHasDropout && !kStoreLSE))
                    {
                        if(param.is_jagged)
                            run_jagged_forward_dispatch<ck_tile::bf16_t,
                                                        kUseCausal,
                                                        kUseSoftmax,
                                                        kStoreLSE,
                                                        kHasBias,
                                                        kHasDropout,
                                                        MaxK>(param, stream);
                        else
                            run_batched_forward_dispatch<ck_tile::bf16_t,
                                                         kUseCausal,
                                                         kUseSoftmax,
                                                         kStoreLSE,
                                                         kHasBias,
                                                         kHasDropout,
                                                         MaxK>(param, stream);
                    }
                });
            });
        });
};
