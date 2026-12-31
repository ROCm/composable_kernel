# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Per-instance compile options of the GDPA forward instances.
function(ck_tile_gdpa_fwd_get_source_compile_options fwd_blob_name out_var)
  set(compile_options)
  # The compiler scheduling mode of the qr_tdm_pingpong instances GDPA's pipeline grew out of:
  # GDPA's read schedules assume it as well.
  if(fwd_blob_name MATCHES "^gdpa_fwd_d128_(fp16|bf16)_.*_gfx125\\.cpp$")
    list(APPEND compile_options -mllvm -amdgpu-expert-scheduling-mode)
  endif()
  # Newer Clang 24 builds flush the LDS (see lds_flush) ahead of every transfer, in the trips too.
  # The kernels that load keys in every trip flush it themselves, ahead of the first transfer and
  # of each copy of staged O rows, as the forward qr_tdm_pingpong instances do. The others keep the
  # compiler's flush: they scale the staged keys in place, and no query tile may read a staged tile
  # before the next one lands on it. A Clang without the feature ignores the option.
  if(fwd_blob_name MATCHES "^gdpa_fwd_d128_(fp16|bf16)_.*_(rotating|prenorm_qkept)_.*_gfx125\\.cpp$"
     AND NOT (DEFINED CMAKE_HIP_COMPILER_VERSION AND CMAKE_HIP_COMPILER_VERSION VERSION_LESS 24))
    list(APPEND compile_options
         -Xclang -target-feature -Xclang -needs-lds-flush-for-async-lds-access)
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
