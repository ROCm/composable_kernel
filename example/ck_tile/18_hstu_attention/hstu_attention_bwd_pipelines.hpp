// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

// default pipelines
#include "hstu_attention_no_softmax_bwd_pipeline_dq.hpp"
#include "hstu_attention_with_softmax_bwd_pipeline_dq_delta.hpp"
#include "hstu_attention_no_softmax_bwd_pipeline_dk_dv.hpp"
#include "hstu_attention_with_softmax_bwd_pipeline_dk_dv.hpp"
// trload pipelines
#include "hstu_attention_no_softmax_bwd_trload_pipeline_dq.hpp"
#include "hstu_attention_with_softmax_bwd_trload_pipeline_dq_delta.hpp"
#include "hstu_attention_no_softmax_bwd_trload_pipeline_dk_dv.hpp"
#include "hstu_attention_with_softmax_bwd_trload_pipeline_dk_dv.hpp"
// tdm_trload pipelines
#include "hstu_attention_no_softmax_bwd_tdm_trload_pipeline_dq.hpp"
#include "hstu_attention_with_softmax_bwd_tdm_trload_pipeline_dq_delta.hpp"
#include "hstu_attention_no_softmax_bwd_tdm_trload_pipeline_dk_dv.hpp"
#include "hstu_attention_with_softmax_bwd_tdm_trload_pipeline_dk_dv.hpp"
// direct_lds_trload pipelines
#include "hstu_attention_no_softmax_bwd_direct_lds_trload_pipeline_dq.hpp"
#include "hstu_attention_with_softmax_bwd_direct_lds_trload_pipeline_dq_delta.hpp"
#include "hstu_attention_no_softmax_bwd_direct_lds_trload_pipeline_dk_dv.hpp"
#include "hstu_attention_with_softmax_bwd_direct_lds_trload_pipeline_dk_dv.hpp"
