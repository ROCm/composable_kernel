# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(INST_TARGETS ${SUPPORTED_GPU_TARGETS})
# Currently only gfx9, gfx11, and gfx12 archs are supported by FMHA
list(FILTER INST_TARGETS INCLUDE REGEX "gfx9|gfx1[12]")
if(NOT INST_TARGETS)
  message(WARNING "Skipping Tile Engine FMHA compilation: No supported GPU targets (gfx9, gfx11, gfx12) found in SUPPORTED_GPU_TARGETS: ${SUPPORTED_GPU_TARGETS}")
  return()
endif()

if(NOT WIN32 AND COMMAND check_cxx_compiler_flag)
  set(CK_GFX12_ONLY_BUILD OFF)
  if(GPU_TARGETS MATCHES "gfx12" AND NOT GPU_TARGETS MATCHES "gfx9|gfx10|gfx11")
    set(CK_GFX12_ONLY_BUILD ON)
  endif()
endif()

# validate user-specified fmha_fwd API list
set(FMHA_FWD_KNOWN_APIS "fwd;fwd_splitkv;fwd_appendkv;pagedkv_prefill")
set(FMHA_FWD_ENABLE_APIS "fwd" CACHE STRING
  "semicolon-separated list of APIs to generate (${FMHA_FWD_KNOWN_APIS}) & link, or \"all\".")
if(BUILD_TESTING)
  # Build instances of all APIs for tests
  message(DEBUG "Enabling all FWD APIs of CK Tile FMHA for because testing is enabled")
  set(FMHA_FWD_ENABLE_APIS "all")
endif()
if(FMHA_FWD_ENABLE_APIS STREQUAL "all")
  set(FMHA_FWD_ENABLE_APIS ${FMHA_FWD_KNOWN_APIS})
endif()

foreach(api ${FMHA_FWD_ENABLE_APIS})
  if(NOT "${api}" IN_LIST FMHA_FWD_KNOWN_APIS)
    message(FATAL_ERROR "${api} isn't a known api: ${FMHA_FWD_KNOWN_APIS}.")
  endif()
endforeach()

# "fwd" is a must-have api for the fmha_fwd example, add it if not specified
if(NOT "fwd" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(PREPEND FMHA_FWD_ENABLE_APIS "fwd")
endif()

file(GLOB_RECURSE CODE_GEN_SCRIPTS CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  ${CMAKE_CURRENT_LIST_DIR}/codegen/*.py
)
# re-run execute_process `generate.py --list_blobs` if any of the codegen scripts change
set_directory_properties(PROPERTIES CMAKE_CONFIGURE_DEPENDS "${CODE_GEN_SCRIPTS}")

list(JOIN INST_TARGETS , FMHA_TARGETS_ARG)

# Select the fwd and bwd --optdim lists by architecture. Since generate.py applies
# one list to all --targets, disallow mixing gfx125x with other architectures
# to avoid generating head dims outside each architecture's intended defaults.
set(FMHA_FWD_HAS_GFX125 FALSE)
set(FMHA_FWD_HAS_NON_GFX125 FALSE)
foreach(inst_target ${INST_TARGETS})
  if(inst_target MATCHES "^gfx125")
    set(FMHA_FWD_HAS_GFX125 TRUE)
  else()
    set(FMHA_FWD_HAS_NON_GFX125 TRUE)
  endif()
endforeach()
if(FMHA_FWD_HAS_GFX125 AND FMHA_FWD_HAS_NON_GFX125)
  message(FATAL_ERROR "CK Tile FMHA: gfx125x cannot be built together with other archs "
                      "(the fwd/bwd --optdim head-dim lists differ per arch). INST_TARGETS: ${INST_TARGETS}")
endif()
# Keep the gfx125 fwd default in sync with the optdim baseline in
# test/ck_tile/fmha/test_fmha_fwd_codegen.py.
set(FMHA_FWD_OPTDIM "" CACHE STRING
  "Comma-separated head dimensions for all FMHA forward APIs; empty uses arch defaults; -1 enables all")
if(FMHA_FWD_OPTDIM STREQUAL "")
  if(FMHA_FWD_HAS_GFX125)
    set(FMHA_FWD_OPTDIM 64,128,192,256)
  else()
    set(FMHA_FWD_OPTDIM 32,64,80,128,256)
  endif()
endif()
set(FMHA_BWD_OPTDIM "" CACHE STRING
  "Comma-separated head dimensions for FMHA backward; empty uses arch defaults; -1 enables all")
if(FMHA_BWD_OPTDIM STREQUAL "")
  if(FMHA_FWD_HAS_GFX125)
    set(FMHA_BWD_OPTDIM 64,128,256)
  else()
    set(FMHA_BWD_OPTDIM 32,64,96,128,256)
  endif()
endif()

# gfx125x does not build the pagedkv_prefill API by default; paged KV then goes through
# split-KV. The pagedkv pipeline gtests are built either way.
option(FMHA_FWD_GFX125_PAGEDKV_PREFILL "Build the pagedkv_prefill API for gfx125x" OFF)
if(FMHA_FWD_HAS_GFX125 AND NOT FMHA_FWD_GFX125_PAGEDKV_PREFILL)
  if("pagedkv_prefill" IN_LIST FMHA_FWD_ENABLE_APIS)
    message(STATUS "CK Tile FMHA FWD: pagedkv_prefill is not built for gfx125x "
                   "(set FMHA_FWD_GFX125_PAGEDKV_PREFILL=ON to build it)")
  endif()
  list(REMOVE_ITEM FMHA_FWD_ENABLE_APIS "pagedkv_prefill")
endif()

string(REPLACE ";" "," FMHA_FWD_APIS "${FMHA_FWD_ENABLE_APIS}")
include(${CMAKE_CURRENT_LIST_DIR}/cmake/fmha_fwd_source_flags.cmake)
set(FMHA_FWD_CODEGEN_RECEIPT 0 CACHE STRING "Codegen receipt for FMHA forward instances")
set(FMHA_BWD_CODEGEN_RECEIPT 3 CACHE STRING "Codegen receipt for FMHA backward instances")
set(FMHA_FWD_CODE_GEN_COMMON_ARGS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  --targets ${FMHA_TARGETS_ARG}
  --api ${FMHA_FWD_APIS}
  --optdim ${FMHA_FWD_OPTDIM}
  --receipt ${FMHA_FWD_CODEGEN_RECEIPT}
)
set(FMHA_BWD_CODE_GEN_COMMON_ARGS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  --targets ${FMHA_TARGETS_ARG}
  --api bwd
  --receipt ${FMHA_BWD_CODEGEN_RECEIPT}
  --optdim ${FMHA_BWD_OPTDIM}
  # --filter fmha_bwd_dot...@fmha_bwd_convert...@fmha_bwd...
)
set(FMHA_BWD_INSTANCE_FILTER "" CACHE STRING
  "fnmatch filter for generated FMHA BWD kernels: dot_do_o@convert_dq@dq_dk_dv. Empty = default.")
set(FMHA_FWD_INSTANCE_FILTER "" CACHE STRING
  "fnmatch filters, one per enabled API; fwd accepts | alternatives. Empty = default.")

if(NOT FMHA_BWD_INSTANCE_FILTER STREQUAL "")
  # must go into COMMON_ARGS so --list_blobs and --output_dir stay in agreement
  list(APPEND FMHA_BWD_CODE_GEN_COMMON_ARGS --filter ${FMHA_BWD_INSTANCE_FILTER})
  message(STATUS "CK Tile FMHA BWD instance filter: ${FMHA_BWD_INSTANCE_FILTER}")
elseif(BUILD_TESTING AND FMHA_FWD_HAS_GFX125 AND FMHA_BWD_CODEGEN_RECEIPT EQUAL 3)
  list(APPEND FMHA_BWD_CODE_GEN_COMMON_ARGS --filter "*@*@*_ndropout_*")
endif()

# Reduce building time by disabling instances that are not currently used in the gtests
# TODO: Consider to use a special receipt for testing only, or even two receipts: a small subset of
# instances for quick CI runs and a larger subset for scheduled runs (the tests skip tests when
# there is no corresponding instance for parameters).
if(NOT FMHA_FWD_INSTANCE_FILTER STREQUAL "")
  list(APPEND FMHA_FWD_CODE_GEN_COMMON_ARGS --filter ${FMHA_FWD_INSTANCE_FILTER})
  message(STATUS "CK Tile FMHA FWD instance filter: ${FMHA_FWD_INSTANCE_FILTER}")
elseif(BUILD_TESTING)
  # Filters are in the order of FMHA_FWD_KNOWN_APIS: fwd,fwd_splitkv_combine@fwd_splitkv,fwd_appendkv,pagedkv_prefill
  # The split-KV entry says *logits* rather than *_nlogits* so that the soft-cap
  # instances are built too: SplitKvSinkSoftCap needs a soft cap and a sink on the
  # same split, and without these instances it would report success while
  # skipping every case that matters. The split-KV filter takes one pattern, so this
  # also pulls in the soft-cap instances without a sink, for 524 more instances.
  set(FMHA_FWD_DEFAULT_FILTER "*_nlogits*_nskip*")
  if(FMHA_FWD_HAS_GFX125 AND FMHA_FWD_CODEGEN_RECEIPT EQUAL 0)
    # FP8's per-head descales are tested at d128 and, on fp8bf16, at the head dims whose tiles
    # differ from d128's: d192 (V rows narrower than Q / K rows) and d256 (two key warps a
    # decode trip). Its block descales are tested at d64 and d128. The other pairs index the
    # scales as these do; the tests skip a missing instance.
    string(JOIN "|" FMHA_FWD_DEFAULT_FILTER
      "*_fp16_*_nlogits*_ndropout*_nskip*"
      "*_bf16_*_nlogits*_ndropout*_nskip*"
      "*_fp8*_nlogits*_nbias*_nskip_nqscale_*"
      "*_fp8*_nlogits*_nbias*_nskip_pertensor_*"
      "fmha_fwd_d128_fp8*_nlogits*_nbias*_nskip_perhead_*"
      "fmha_fwd_d192_fp8bf16_*_nlogits*_nbias*_nskip_perhead_*"
      "fmha_fwd_d256_fp8bf16_*_nlogits*_nbias*_nskip_perhead_*"
      "fmha_fwd_d128_fp8*_nlogits*_nbias*_nskip_blockscale_*"
      "fmha_fwd_d64_fp8*_nlogits*_nbias*_nskip_blockscale_*"
      "*_mxfp8*_nlogits*_nbias*_nskip*")
  endif()
  list(APPEND FMHA_FWD_CODE_GEN_COMMON_ARGS --filter "${FMHA_FWD_DEFAULT_FILTER},*@*logits*_nbias*,*,*_nlogits*_nskip*_pagedkv*")
endif()

# generate a list of kernels, but not actually emit files at config sta
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${FMHA_FWD_CODE_GEN_COMMON_ARGS}
  --list_blobs ${CMAKE_CURRENT_BINARY_DIR}/fwd_blob_list.txt
  RESULT_VARIABLE ret
)
if(ret AND NOT ret EQUAL 0)
  message(FATAL_ERROR "CK Tile FMHA FAILED to generate a list of FWD kernels via Python.")
endif()

execute_process(
  COMMAND ${Python3_EXECUTABLE} ${FMHA_BWD_CODE_GEN_COMMON_ARGS}
  --list_blobs ${CMAKE_CURRENT_BINARY_DIR}/bwd_blob_list.txt
  RESULT_VARIABLE ret
)
if(ret AND NOT ret EQUAL 0)
  message(FATAL_ERROR "CK Tile FMHA FAILED to generate a list of BWD kernels via Python.")
endif()

# NOTE: for cmake, the FMHA_FWD_GEN_BLOBS/FMHA_BWD_GEN_BLOBS files must be in the same directory
#       as current cmake list, otherwise will not figure out the dependency properly
file(STRINGS ${CMAKE_CURRENT_BINARY_DIR}/fwd_blob_list.txt FMHA_FWD_GEN_BLOBS)
file(STRINGS ${CMAKE_CURRENT_BINARY_DIR}/bwd_blob_list.txt FMHA_BWD_GEN_BLOBS)

add_custom_command(
  OUTPUT ${FMHA_FWD_GEN_BLOBS}
  COMMAND ${Python3_EXECUTABLE} ${FMHA_FWD_CODE_GEN_COMMON_ARGS}
  --output_dir ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${CODE_GEN_SCRIPTS}
  COMMENT "Generate CK Tile FMHA FWD kernels"
  VERBATIM
)

add_custom_command(
  OUTPUT ${FMHA_BWD_GEN_BLOBS}
  COMMAND ${Python3_EXECUTABLE} ${FMHA_BWD_CODE_GEN_COMMON_ARGS}
  --output_dir ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${CODE_GEN_SCRIPTS}
  COMMENT "Generate CK Tile FMHA BWD kernels"
)

set(FMHA_FWD_INSTANCES "tile_fmha_fwd_instances")
set(FMHA_BWD_INSTANCES "tile_fmha_bwd_instances")

message(DEBUG "adding instances ${FMHA_FWD_INSTANCES}")
# to save build time, exclude the target from "all" target of "01_fmha" directory and its ancestors
add_library(${FMHA_FWD_INSTANCES} OBJECT EXCLUDE_FROM_ALL)
target_include_directories(${FMHA_FWD_INSTANCES} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_sources(${FMHA_FWD_INSTANCES} PRIVATE ${FMHA_FWD_GEN_BLOBS})
set_source_files_properties(${FMHA_FWD_GEN_BLOBS} PROPERTIES LANGUAGE HIP)
ck_tile_fmha_fwd_apply_source_compile_options("${INST_TARGETS}" ${FMHA_FWD_GEN_BLOBS})
set_property(TARGET ${FMHA_FWD_INSTANCES} PROPERTY HIP_ARCHITECTURES ${INST_TARGETS})

message(DEBUG "adding instances ${FMHA_BWD_INSTANCES}")
add_library(${FMHA_BWD_INSTANCES} OBJECT EXCLUDE_FROM_ALL)
target_include_directories(${FMHA_BWD_INSTANCES} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_sources(${FMHA_BWD_INSTANCES} PRIVATE ${FMHA_BWD_GEN_BLOBS})
set_source_files_properties(${FMHA_BWD_GEN_BLOBS} PROPERTIES LANGUAGE HIP)
set_property(TARGET ${FMHA_BWD_INSTANCES} PROPERTY HIP_ARCHITECTURES ${INST_TARGETS})

set(FMHA_FWD_PRIVATE_COMPILE_OPTIONS)
set(FMHA_BWD_PRIVATE_COMPILE_OPTIONS)
set(FMHA_FWD_INTERFACE_COMPILE_OPTIONS)
set(FMHA_BWD_INTERFACE_COMPILE_OPTIONS)

# NOTE: we turn off undefined-func-template to let source compile without explicit declare function specializations
#       ... because they are auto-generated
list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -Wno-undefined-func-template)
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -Wno-undefined-func-template)

# Allow comparing floating points directly in order to check sentinel values.
# Also needed on the INTERFACE side: the example/test executables include the
# same pipeline headers, and any pipeline whose sentinel check is instantiated
# from their TU would otherwise trip -Werror,-Wfloat-equal.
list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -Wno-float-equal)
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -Wno-float-equal)
list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -Wno-float-equal)
list(APPEND FMHA_BWD_INTERFACE_COMPILE_OPTIONS -Wno-float-equal)

# NOTE: this is dangerous since will change the whole kernel to flush denormals
#       WIP with compiler team for an exp2 intrinsic..., then remove this
if(NOT DEFINED FMHA_FWD_FAST_EXP2)
  set(FMHA_FWD_FAST_EXP2 ON)
endif()

if(FMHA_FWD_FAST_EXP2)
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_FAST_EXP2=1 -fgpu-flush-denormals-to-zero)
else()
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_FAST_EXP2=0)
endif()
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -fgpu-flush-denormals-to-zero)

# The gfx1250 entries of the split-KV decode instances that combine in the kernel take the
# arguments their prologue reads first as leading scalars (FmhaFwdSplitKVKernel::PreloadKargs):
# preload them into SGPRs. Kernel entries whose first argument is a struct are not affected.
if("gfx1250" IN_LIST INST_TARGETS)
  check_cxx_compiler_flag("-mllvm -amdgpu-kernarg-preload-count=15" HAS_KERNARG_PRELOAD_COUNT)
  if(HAS_KERNARG_PRELOAD_COUNT)
    list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS
      "SHELL: -mllvm -amdgpu-kernarg-preload-count=15")
  endif()
endif()

# Post-RA scheduling is off library-wide (see the top-level CMakeLists). The
# gfx12 backward kernel wants it on, so enable it here and only here -- no other
# CK operation and no other architecture is affected.
if(CK_GFX12_ONLY_BUILD)
  check_cxx_compiler_flag("-mllvm -enable-post-misched=1" HAS_ENABLE_POST_MISCHED_ON)
  if(HAS_ENABLE_POST_MISCHED_ON)
    message(STATUS "gfx12-only build: enabling post-RA scheduling for FMHA bwd")
    list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS "SHELL: -mllvm -enable-post-misched=1")
  endif()
endif()

# Plain masked/plain gfx1250 bf16 d128 TDM training instances benefit
# from latency-oriented pre-RA scheduling with this pipelined implementation.
# Batch and group share the tile and the tuned schedule, so both get the flags.
# Exclude decode, short-sequence overrides, other precisions and architectures:
# those cases use different code and require separate measurements.
# The pattern silently stopped matching once (_ntrload -> _ntl); the match count
# warns rather than errors, since a filtered build may legitimately match none.
option(FMHA_BWD_GFX1250_D128_BF16_MAX_ILP
  "use max-ilp for plain gfx1250 bf16 d128 TDM training instances" ON)
if(FMHA_BWD_GFX1250_D128_BF16_MAX_ILP AND "gfx1250" IN_LIST INST_TARGETS)
  check_cxx_compiler_flag("-mllvm -amdgpu-sched-strategy=max-ilp"
    HAS_FMHA_BWD_MAX_ILP)
  if(HAS_FMHA_BWD_MAX_ILP)
    set(FMHA_BWD_MAX_ILP_HITS 0)
    foreach(bwd_blob IN LISTS FMHA_BWD_GEN_BLOBS)
      get_filename_component(bwd_blob_name "${bwd_blob}" NAME)
      if(bwd_blob_name MATCHES "^fmha_bwd_d128_bf16_(batch|group)_.*_maxq0_tdm_npad_nbias_ndbias_(nmask|mask)_ndropout_ndeterministic_(ntrload|ntl)_gfx125\\.cpp$")
        math(EXPR FMHA_BWD_MAX_ILP_HITS "${FMHA_BWD_MAX_ILP_HITS} + 1")
        set_property(SOURCE "${bwd_blob}" APPEND PROPERTY COMPILE_OPTIONS
          "-mllvm" "-amdgpu-sched-strategy=max-ilp")
        if(bwd_blob_name MATCHES "_nmask_")
          # Compiler-managed SCHED_MODE=2: LLVM inserts the required
          # s_wait_alu VA_VDST/VM_VSRC waits; no manual hazard removal.
          set_property(SOURCE "${bwd_blob}" APPEND PROPERTY COMPILE_OPTIONS
            "-mllvm" "-amdgpu-expert-scheduling-mode" "-mllvm" "-amdgpu-hard-clause-length-limit=1")
        endif()
      endif()
    endforeach()
    if(FMHA_BWD_MAX_ILP_HITS EQUAL 0)
      message(WARNING "FMHA_BWD_GFX1250_D128_BF16_MAX_ILP matched no generated "
        "blob. If d128 bf16 gfx1250 instances were generated, the codegen "
        "naming changed and the tuned kernel is being built unscheduled.")
    else()
      message(STATUS "FMHA bwd max-ilp: ${FMHA_BWD_MAX_ILP_HITS} instance(s)")
    endif()
  endif()
endif()

# Per-kernel VGPR/SGPR/LDS/scratch/spill and occupancy remarks, on stderr at
# compile time. Must hang off the instance targets: the generated blobs are
# LANGUAGE HIP, so they take CMAKE_HIP_FLAGS and never see CMAKE_CXX_FLAGS.
# One remark block per kernel -- narrow the instance set before enabling.
option(FMHA_RESOURCE_USAGE
  "emit -Rpass-analysis=kernel-resource-usage remarks for FMHA instances" OFF)
if(FMHA_RESOURCE_USAGE)
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -Rpass-analysis=kernel-resource-usage)
  list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -Rpass-analysis=kernel-resource-usage)
endif()

# conditionally enable call to the fwd_splitkv API in fmha_fwd example and tests
if("fwd_splitkv" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_SPLITKV_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_SPLITKV_API=0)
endif()

# conditionally enable call to the fwd_appendkv API in fmha_fwd example and tests
if("fwd_appendkv" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_APPENDKV_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_APPENDKV_API=0)
endif()

# conditionally enable call to the pagedkv_prefill API in fmha_fwd example and tests
if("pagedkv_prefill" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_PAGEDKV_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_PAGEDKV_API=0)
endif()

# conditionally enable call to the batch_prefill API in fmha_fwd example and tests
if("batch_prefill" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_BATCH_PREFILL_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_BATCH_PREFILL_API=0)
endif()

# conditionally specify the use of OCP_FP8
if(CK_USE_OCP_FP8)
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_USE_OCP_FP8)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_USE_OCP_FP8)
endif()

set(FMHA_HAS_RDNA_TARGET OFF)
set(FMHA_HAS_NON_RDNA_TARGET OFF)
foreach(inst_target ${INST_TARGETS})
  if(inst_target MATCHES "^(gfx11|gfx12)")
    set(FMHA_HAS_RDNA_TARGET ON)
  else()
    set(FMHA_HAS_NON_RDNA_TARGET ON)
  endif()
endforeach()

if(FMHA_HAS_RDNA_TARGET)
  set(FMHA_FWD_RDNA_GEN_BLOBS)
  foreach(fwd_blob ${FMHA_FWD_GEN_BLOBS})
    if(fwd_blob MATCHES "_gfx1[12][^/]*\\.cpp$")
      list(APPEND FMHA_FWD_RDNA_GEN_BLOBS ${fwd_blob})
    endif()
  endforeach()

  if(FMHA_FWD_RDNA_GEN_BLOBS)
    set_property(SOURCE ${FMHA_FWD_RDNA_GEN_BLOBS}
      APPEND PROPERTY COMPILE_DEFINITIONS CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5)
  endif()

  if(NOT FMHA_HAS_NON_RDNA_TARGET)
    list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5)
  endif()
endif()

# use RTN_ASM on float to bfloat16 conversion by default, align with FA upstream
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=3)
list(APPEND FMHA_BWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=3)

target_compile_options(${FMHA_FWD_INSTANCES}
  PRIVATE ${FMHA_FWD_PRIVATE_COMPILE_OPTIONS}
  INTERFACE ${FMHA_FWD_INTERFACE_COMPILE_OPTIONS})
target_compile_options(${FMHA_BWD_INSTANCES} 
  PRIVATE ${FMHA_BWD_PRIVATE_COMPILE_OPTIONS}
  INTERFACE ${FMHA_BWD_INTERFACE_COMPILE_OPTIONS})

set(EXAMPLE_FMHA_FWD "tile_example_fmha_fwd")
set(EXAMPLE_FMHA_BWD "tile_example_fmha_bwd")

message(DEBUG "adding example ${EXAMPLE_FMHA_FWD}")
# not using add_example_executable() to add this target, since we don't want this to be included in
# "make all/install/check"
add_executable(${EXAMPLE_FMHA_FWD} EXCLUDE_FROM_ALL example_fmha_fwd.cpp)
target_link_libraries(${EXAMPLE_FMHA_FWD} ${FMHA_FWD_INSTANCES})
target_include_directories(${EXAMPLE_FMHA_FWD} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
set_property(TARGET ${EXAMPLE_FMHA_FWD} PROPERTY HIP_ARCHITECTURES ${INST_TARGETS})

message(DEBUG "adding example ${EXAMPLE_FMHA_BWD}")
# not using add_example_executable() to add this target, since we don't want this to be included in
# "make all/install/check"
add_executable(${EXAMPLE_FMHA_BWD} EXCLUDE_FROM_ALL example_fmha_bwd.cpp)
target_link_libraries(${EXAMPLE_FMHA_BWD} ${FMHA_BWD_INSTANCES})
target_include_directories(${EXAMPLE_FMHA_BWD} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
set_property(TARGET ${EXAMPLE_FMHA_BWD} PROPERTY HIP_ARCHITECTURES ${INST_TARGETS})

# TODO: we have to turn off this global prop, otherwise the progress bar generated
# by cmake will print too many files, execvp: /bin/sh: Argument list too long
# however, this property may affect global
# TODO: consider codegen a makefile by us
set_property(GLOBAL PROPERTY RULE_MESSAGES OFF)
