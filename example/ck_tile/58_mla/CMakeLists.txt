# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(MLA_TARGETS ${SUPPORTED_GPU_TARGETS})
list(FILTER MLA_TARGETS INCLUDE REGEX "^gfx125")
if(NOT MLA_TARGETS)
  message(DEBUG "Skipping the CK Tile MLA example: its kernels need gfx125x")
  return()
endif()

set(MLA_DECODE_INSTANCES "tile_mla_decode_instances")
set(MLA_DECODE_SOURCES mla_decode.cpp mla_decode_fp8.cpp)
add_library(${MLA_DECODE_INSTANCES} OBJECT EXCLUDE_FROM_ALL ${MLA_DECODE_SOURCES})
set_source_files_properties(${MLA_DECODE_SOURCES} PROPERTIES LANGUAGE HIP)
set_property(TARGET ${MLA_DECODE_INSTANCES} PROPERTY HIP_ARCHITECTURES ${MLA_TARGETS})
target_include_directories(${MLA_DECODE_INSTANCES} PUBLIC ${CMAKE_CURRENT_LIST_DIR})
# exp2 is a single instruction with denormals flushed; 5: the hardware bf16 conversion
target_compile_options(${MLA_DECODE_INSTANCES} PRIVATE
  -Wno-float-equal -fgpu-flush-denormals-to-zero -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5)
# Without it an LDS read waits until all WMMAs issued before it are done.
target_compile_options(${MLA_DECODE_INSTANCES} PRIVATE
  "SHELL:-mllvm -amdgpu-expert-scheduling-mode")
# The kernels flush the LDS themselves, early and through bytes that no transfer writes. The flush
# that clang 24 adds ahead of every transfer costs its full time, and goes through LDS address 0,
# which the transfers of other waves write. The host target, which has no such feature, ignores it.
if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 24)
  target_compile_options(${MLA_DECODE_INSTANCES} PRIVATE
    "SHELL:-Xclang -target-feature -Xclang -needs-lds-flush-for-async-lds-access")
endif()

option(MLA_RESOURCE_USAGE "emit kernel-resource-usage remarks for the MLA instances" OFF)
if(MLA_RESOURCE_USAGE)
  target_compile_options(${MLA_DECODE_INSTANCES} PRIVATE -Rpass-analysis=kernel-resource-usage)
endif()

set(EXAMPLE_MLA_DECODE "tile_example_mla_decode")
add_executable(${EXAMPLE_MLA_DECODE} EXCLUDE_FROM_ALL example_mla_decode.cpp)
target_link_libraries(${EXAMPLE_MLA_DECODE} PRIVATE ${MLA_DECODE_INSTANCES})
target_compile_options(${EXAMPLE_MLA_DECODE} PRIVATE -Wno-float-equal)
