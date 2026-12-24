// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

// default pipelines
#include "hstu_attention_with_softmax_fwd_pipeline.hpp"
#include "hstu_attention_no_softmax_fwd_pipeline.hpp"
// trload pipelines
#include "hstu_attention_with_softmax_fwd_trload_pipeline.hpp"
#include "hstu_attention_no_softmax_fwd_trload_pipeline.hpp"
// direct_lds trload pipelines
#include "hstu_attention_with_softmax_fwd_direct_lds_trload_pipeline.hpp"
#include "hstu_attention_no_softmax_fwd_direct_lds_trload_pipeline.hpp"
// tdm_trload pipelines
#include "hstu_attention_with_softmax_fwd_tdm_trload_pipeline.hpp"
#include "hstu_attention_no_softmax_fwd_tdm_trload_pipeline.hpp"
// splitkv combine pipelines
#include "hstu_attention_with_softmax_fwd_splitkv_combine_pipeline.hpp"
#include "hstu_attention_no_softmax_fwd_splitkv_combine_pipeline.hpp"
