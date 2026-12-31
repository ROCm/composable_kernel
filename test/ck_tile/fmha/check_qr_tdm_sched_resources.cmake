# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Resource check for BlockFmhaPipelineQRKSVSTdmSched kernels linked into an FMHA test binary.
# Every FP16/BF16 scheduled kernel is tuned for zero scratch / zero VGPR spills, and each
# workgroup occupancy tier on gfx125x (1,024 VGPRs/SIMD, 128 threads = 1 wave/SIMD/WG) must stay
# within its per-wave VGPR ceiling: <= 1,024 for o1, <= 512 for o2, and <= 336 for o3.
# A compiler or policy change that spills to scratch would still pass numerical tests, so fail
# visibly at link / CTest time instead.
#
# Extracts gfx125x code objects from TEST_BINARY (llvm-objdump --offloading), reads AMDGPU
# metadata (llvm-readelf --notes), and requires .private_segment_fixed_size == 0,
# .vgpr_spill_count == 0, and .vgpr_count <= tier ceiling for every scheduled kernel.
#
# Usage: cmake -DTEST_BINARY=<exe> -DLLVM_OBJDUMP=<llvm-objdump> -DLLVM_READELF=<llvm-readelf>
#              [-DEXPECTED_MIN_KERNELS=<n>] [-DEXPECTED_MIN_D128_512_KERNELS=<n>]
#              [-DDELETE_ON_FAILURE=ON] -DWORK_DIR=<dir>
#              -P check_qr_tdm_sched_resources.cmake

foreach(var TEST_BINARY LLVM_OBJDUMP LLVM_READELF WORK_DIR)
    if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
        message(FATAL_ERROR "check_qr_tdm_sched_resources: ${var} is not set")
    endif()
endforeach()

if(NOT DEFINED EXPECTED_MIN_KERNELS OR "${EXPECTED_MIN_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_KERNELS 1)
endif()
if(NOT DEFINED EXPECTED_MIN_D128_512_KERNELS OR "${EXPECTED_MIN_D128_512_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_D128_512_KERNELS 0)
endif()

macro(_fail_resource_check msg)
    file(REMOVE_RECURSE "${WORK_DIR}")
    if(DELETE_ON_FAILURE)
        file(REMOVE "${TEST_BINARY}")
    endif()
    message(FATAL_ERROR "${msg}")
endmacro()

# llvm-objdump --offloading writes extracted images next to its input, so work on a copy.
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
get_filename_component(bin_name "${TEST_BINARY}" NAME)
file(COPY "${TEST_BINARY}" DESTINATION "${WORK_DIR}")
execute_process(COMMAND "${LLVM_OBJDUMP}" --offloading "${WORK_DIR}/${bin_name}"
                WORKING_DIRECTORY "${WORK_DIR}"
                RESULT_VARIABLE rc
                OUTPUT_QUIET)
if(NOT rc EQUAL 0)
    _fail_resource_check("llvm-objdump --offloading failed (${rc}) on ${TEST_BINARY}")
endif()

file(GLOB code_objects "${WORK_DIR}/${bin_name}.*gfx125*")
if(NOT code_objects)
    _fail_resource_check("no gfx125x code object found in ${TEST_BINARY}")
endif()

set(num_kernels 0)
set(num_o1_kernels 0)
set(num_o2_kernels 0)
set(num_o3_kernels 0)
set(num_d128_512_kernels 0)
set(failures "")
foreach(co ${code_objects})
    execute_process(COMMAND "${LLVM_READELF}" --notes "${co}"
                    RESULT_VARIABLE rc
                    OUTPUT_VARIABLE notes)
    if(NOT rc EQUAL 0)
        _fail_resource_check("llvm-readelf --notes failed (${rc}) on ${co}")
    endif()
    string(REPLACE "\n" ";" lines "${notes}")
    # Kernel metadata keys are sorted, so .private_segment_fixed_size, .vgpr_count, and
    # .vgpr_spill_count follow that kernel's .name.
    set(name "")
    set(is_sched FALSE)
    set(vgpr_limit 1024)
    foreach(line ${lines})
        if(line MATCHES "^[ ]+\\.name:[ ]+([^ ]+)")
            set(name "${CMAKE_MATCH_1}")
            set(is_sched FALSE)
            set(vgpr_limit 1024)
            if(name MATCHES "31BlockFmhaPipelineQRKSVSTdmSchedI" AND
               NOT name MATCHES "GroupWgpL2KernelProbe")
                set(is_sched TRUE)
                math(EXPR num_kernels "${num_kernels} + 1")
                if(name MATCHES "6kentry(INS_8gfx125_tE|I)Li3EN")
                    set(vgpr_limit 336)
                    math(EXPR num_o3_kernels "${num_o3_kernels} + 1")
                elseif(name MATCHES "6kentry(INS_8gfx125_tE|I)Li2EN")
                    set(vgpr_limit 512)
                    math(EXPR num_o2_kernels "${num_o2_kernels} + 1")
                elseif(name MATCHES "6kentry(INS_8gfx125_tE|I)Li1EN")
                    # Co-resident 140 KiB D128 {128,64}x128 tiles launch at kBlockPerCu = 1 but
                    # pair two workgroups per CU (GroupWgpL2 / 2-WG residency), requiring <= 512
                    # VGPRs per wave on gfx125x (1,024 VGPRs/SIMD); 8-wave D128 256x128 also
                    # places 2 waves/SIMD within one workgroup (<= 512 VGPRs/wave).
                    if(name MATCHES "sequenceIJLi(256|128|64)ELi128ELi32ELi128ELi32ELi128EEE")
                        set(vgpr_limit 512)
                        math(EXPR num_d128_512_kernels "${num_d128_512_kernels} + 1")
                    else()
                        set(vgpr_limit 1024)
                    endif()
                    math(EXPR num_o1_kernels "${num_o1_kernels} + 1")
                else()
                    list(APPEND failures
                         "unrecognized kentry occupancy mangling in ${name}")
                endif()
            endif()
        elseif(is_sched AND
               line MATCHES "^[ ]+\\.(private_segment_fixed_size|vgpr_spill_count):[ ]+([0-9]+)")
            if(NOT CMAKE_MATCH_2 EQUAL 0)
                list(APPEND failures "${CMAKE_MATCH_1} = ${CMAKE_MATCH_2} in ${name}")
            endif()
        elseif(is_sched AND line MATCHES "^[ ]+\\.vgpr_count:[ ]+([0-9]+)")
            if(CMAKE_MATCH_1 GREATER vgpr_limit)
                list(APPEND failures
                     ".vgpr_count = ${CMAKE_MATCH_1} > ${vgpr_limit} in ${name}")
            endif()
        endif()
    endforeach()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")

if(num_kernels LESS EXPECTED_MIN_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_KERNELS} BlockFmhaPipelineQRKSVSTdmSched kernels in "
        "${TEST_BINARY}, found ${num_kernels}")
endif()
if(num_d128_512_kernels LESS EXPECTED_MIN_D128_512_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_D128_512_KERNELS} D128 {256,128,64}x128 512-VGPR "
        "BlockFmhaPipelineQRKSVSTdmSched kernels in ${TEST_BINARY}, found ${num_d128_512_kernels}")
endif()
if(failures)
    string(REPLACE ";" "\n" failures "${failures}")
    _fail_resource_check("qr_tdm_sched kernels violate resource/spill budget:\n${failures}")
endif()
message(STATUS
    "qr_tdm_sched resources (${bin_name}): ${num_kernels} kernels "
    "(o1=${num_o1_kernels} [d128_512=${num_d128_512_kernels}], o2=${num_o2_kernels}, "
    "o3=${num_o3_kernels}), "
    "no scratch, no VGPR spills, within occupancy VGPR limits")
