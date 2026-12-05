# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

function(ck_tile_fmha_fwd_get_source_compile_options fwd_blob_name out_var)
  set(compile_options)
  # Keep the compiler scheduling mode used by the validated qr_tdm_sched (fp16/bf16) and
  # qr_tdm_fp8_sched instances, and use
  # it for the forward qr_tdm_pingpong ones at either input width (gfx1250 fp8: prefill +0.8%,
  # decode +5% geomean), but the 16-bit ones that store the LSE and sync an fp32 row sum across
  # lanes every trip: dropout's, and the 16-row tiles that exchange S (d512's). Built in this
  # mode, which leaves the ALU dependency checks to the compiler, such per-trip syncs gave
  # intermittently wrong O and LSE values (develop kept every LSE instance out); the other
  # instances sync their row sums once, after the main loop. (The split-KV instances,
  # fmha_fwd_splitkv_*, keep the default.)
  # Clang before 24 omits a required wait after the MX async scale loads in this mode (both
  # pipelines stage MX scales so).
  if(fwd_blob_name MATCHES "^fmha_fwd_d(64|128|192)_(fp16|bf16)_.*_qr_tdm_sched(_.*)?_gfx125\\.cpp$"
     OR (fwd_blob_name MATCHES "^fmha_fwd_d[0-9]+_[a-z0-9]+_.*_qr_tdm_(pingpong|fp8_sched)(_.*)?_gfx125\\.cpp$"
         AND NOT fwd_blob_name MATCHES
           "^fmha_fwd_d[0-9]+_(fp16|bf16)_.*(_lse_dropout_|_b16x[0-9x]+_r1x[2-9]x1_r1x[0-9]x1_.*_lse_)"
         AND NOT (fwd_blob_name MATCHES "_mx_" AND DEFINED CMAKE_HIP_COMPILER_VERSION
                  AND CMAKE_HIP_COMPILER_VERSION VERSION_LESS 24)))
    list(APPEND compile_options -mllvm -amdgpu-expert-scheduling-mode)
  endif()
  # Break large PHIs so blockscale and non-MX D64 keep the loop-carried K group in dwords.
  if(fwd_blob_name MATCHES "^fmha_fwd_d[0-9]+_[a-z0-9]+_.*_qr_tdm_fp8_sched_.*_blockscale_ntrload_.*_gfx125\\.cpp$"
     OR fwd_blob_name MATCHES "^fmha_fwd_d64_[a-z0-9]+_.*_qr_tdm_fp8_sched_.*_(nqscale|pertensor|perhead)_ntrload_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-codegenprepare-force-break-large-phis)
  endif()
  # D128/D256 MX instances keep the scale copy's uniform branches free of StructurizeCFG flow flags.
  if(fwd_blob_name MATCHES "^fmha_fwd_d(128|256)_mxfp8[a-z0-9]*_.*_qr_tdm_fp8_sched_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -structurizecfg-skip-uniform-regions)
  endif()
  # D256 non-MX instances allocate better with the dummy register allocation priority advisor.
  if(fwd_blob_name MATCHES "^fmha_fwd_d256_fp8[a-z0-9]*_.*_qr_tdm_fp8_sched_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -regalloc-enable-priority-advisor=dummy)
  endif()
  set(${out_var} "${compile_options}" PARENT_SCOPE)
endfunction()

# Apply the per-source options above when the targets include any gfx125 family arch.
function(ck_tile_fmha_fwd_apply_source_compile_options inst_targets)
  list(FILTER inst_targets INCLUDE REGEX "^gfx125")
  if(NOT inst_targets)
    return()
  endif()
  foreach(fwd_blob IN LISTS ARGN)
    get_filename_component(fwd_blob_name "${fwd_blob}" NAME)
    ck_tile_fmha_fwd_get_source_compile_options("${fwd_blob_name}" fwd_blob_compile_options)
    if(fwd_blob_compile_options)
      set_property(SOURCE "${fwd_blob}" APPEND PROPERTY COMPILE_OPTIONS ${fwd_blob_compile_options})
    endif()
  endforeach()
endfunction()
