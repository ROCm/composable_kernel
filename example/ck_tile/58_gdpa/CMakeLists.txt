# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# GDPA (O = act(scale * Q K^T) V) runs on gfx125x only
set(INST_TARGETS ${SUPPORTED_GPU_TARGETS})
list(FILTER INST_TARGETS INCLUDE REGEX "^gfx125")
if(NOT INST_TARGETS)
  message(DEBUG "Skipping CK Tile GDPA: no gfx125x target in SUPPORTED_GPU_TARGETS: ${SUPPORTED_GPU_TARGETS}")
  return()
endif()

file(GLOB_RECURSE GDPA_CODE_GEN_SCRIPTS CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  ${CMAKE_CURRENT_LIST_DIR}/codegen/*.py
)
# re-run `generate.py --list_blobs` if any of the codegen scripts change
set_directory_properties(PROPERTIES CMAKE_CONFIGURE_DEPENDS "${GDPA_CODE_GEN_SCRIPTS}")

list(JOIN INST_TARGETS , GDPA_TARGETS_ARG)
set(GDPA_FWD_CODE_GEN_COMMON_ARGS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  --targets ${GDPA_TARGETS_ARG}
  --api fwd
)
set(GDPA_FWD_INSTANCE_FILTER "" CACHE STRING
  "fnmatch filter on the GDPA forward instance names ('|' between alternatives); empty: all")
if(NOT GDPA_FWD_INSTANCE_FILTER STREQUAL "")
  # in COMMON_ARGS so --list_blobs and --output_dir agree
  list(APPEND GDPA_FWD_CODE_GEN_COMMON_ARGS --filter ${GDPA_FWD_INSTANCE_FILTER})
  message(STATUS "CK Tile GDPA FWD instance filter: ${GDPA_FWD_INSTANCE_FILTER}")
endif()

execute_process(
  COMMAND ${Python3_EXECUTABLE} ${GDPA_FWD_CODE_GEN_COMMON_ARGS}
  --list_blobs ${CMAKE_CURRENT_BINARY_DIR}/gdpa_fwd_blob_list.txt
  RESULT_VARIABLE ret
)
if(ret AND NOT ret EQUAL 0)
  message(FATAL_ERROR "CK Tile GDPA FAILED to generate a list of FWD kernels via Python.")
endif()
file(STRINGS ${CMAKE_CURRENT_BINARY_DIR}/gdpa_fwd_blob_list.txt GDPA_FWD_GEN_BLOBS)

add_custom_command(
  OUTPUT ${GDPA_FWD_GEN_BLOBS}
  COMMAND ${Python3_EXECUTABLE} ${GDPA_FWD_CODE_GEN_COMMON_ARGS}
  --output_dir ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${GDPA_CODE_GEN_SCRIPTS}
  COMMENT "Generate CK Tile GDPA FWD kernels"
  VERBATIM
)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/gdpa_fwd_source_flags.cmake)

set(GDPA_FWD_INSTANCES "tile_gdpa_fwd_instances")
# to save build time, exclude the target from "all"
add_library(${GDPA_FWD_INSTANCES} OBJECT EXCLUDE_FROM_ALL)
target_include_directories(${GDPA_FWD_INSTANCES} PUBLIC ${CMAKE_CURRENT_LIST_DIR})
target_sources(${GDPA_FWD_INSTANCES} PRIVATE ${GDPA_FWD_GEN_BLOBS})
set_source_files_properties(${GDPA_FWD_GEN_BLOBS} PROPERTIES LANGUAGE HIP)
ck_tile_gdpa_fwd_apply_source_compile_options(${GDPA_FWD_GEN_BLOBS})
set_property(TARGET ${GDPA_FWD_INSTANCES} PROPERTY HIP_ARCHITECTURES ${INST_TARGETS})

# The same flags the FMHA forward instances take (GDPA shares the FMHA forward kernel):
# - the generated sources specialize declared templates;
# - the pipelines compare floats against sentinels (also for includers of the headers);
# - the fast exp2 variant and flushed denormals (GDPA's activation ignores exp2; the variant is
#   part of the kernel type);
# - gfx12 float -> bf16 rounding (CK_TILE_FLOAT_TO_BFLOAT16_STANDARD_CNAN) on both sides, so
#   host references round as the kernels do.
target_compile_options(${GDPA_FWD_INSTANCES}
  PRIVATE
    -Wno-undefined-func-template
    -Wno-float-equal
    -DCK_TILE_FMHA_FWD_FAST_EXP2=1
    -fgpu-flush-denormals-to-zero
    -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5
  INTERFACE
    -Wno-float-equal
    -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5
)

set(EXAMPLE_GDPA_FWD "tile_example_gdpa_fwd")
# not add_example_executable(): kept out of "make all/install/check" like tile_example_fmha_fwd
add_executable(${EXAMPLE_GDPA_FWD} EXCLUDE_FROM_ALL example_gdpa_fwd.cpp)
target_link_libraries(${EXAMPLE_GDPA_FWD} ${GDPA_FWD_INSTANCES})
set_property(TARGET ${EXAMPLE_GDPA_FWD} PROPERTY HIP_ARCHITECTURES ${INST_TARGETS})
