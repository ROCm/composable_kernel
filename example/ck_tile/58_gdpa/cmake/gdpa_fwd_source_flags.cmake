# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Per-instance compile options of the GDPA forward instances.
function(ck_tile_gdpa_fwd_get_source_compile_options fwd_blob_name out_var)
  set(compile_options)
  # The compiler scheduling mode the qr_tdm_pingpong instances GDPA's pipeline grew out of were
  # tuned with, which GDPA's were measured with too.
  if(fwd_blob_name MATCHES "^gdpa_fwd_d128_(fp16|bf16)_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-expert-scheduling-mode)
  endif()
  set(${out_var} "${compile_options}" PARENT_SCOPE)
endfunction()

function(ck_tile_gdpa_fwd_apply_source_compile_options)
  foreach(fwd_blob IN LISTS ARGN)
    get_filename_component(fwd_blob_name "${fwd_blob}" NAME)
    ck_tile_gdpa_fwd_get_source_compile_options("${fwd_blob_name}" fwd_blob_compile_options)
    if(fwd_blob_compile_options)
      set_property(SOURCE "${fwd_blob}" APPEND PROPERTY COMPILE_OPTIONS ${fwd_blob_compile_options})
    endif()
  endforeach()
endfunction()
