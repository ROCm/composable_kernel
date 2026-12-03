# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(FMHA_FWD_INSTANCES "tile_fmha_fwd_instances")
set(FMHA_BWD_INSTANCES "tile_fmha_bwd_instances")
set(TEST_NAME "test_ck_tile_fmha")

set(FMHA_FWD_SPLITKV_CODEGEN_PY_TEST test_ck_tile_fmha_fwd_splitkv_codegen)
add_test(
    NAME ${FMHA_FWD_SPLITKV_CODEGEN_PY_TEST}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_fmha_fwd_splitkv_codegen.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(${FMHA_FWD_SPLITKV_CODEGEN_PY_TEST}
    PROPERTIES LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

# No FMHA_FWD_ENABLE_APIS check: example/ sets it to "all" under BUILD_TESTING,
# but only in its own scope, so here it still reads the cache default "fwd".
# gfx11-generic builds carry the gfx1100 tile too; the test skips itself on any
# device other than gfx1100.
if(SUPPORTED_GPU_TARGETS MATCHES "gfx1100|gfx11-generic" AND
   TARGET ${FMHA_FWD_INSTANCES})
    set(FMHA_FWD_SPLITKV_GFX1100_TEST test_ck_tile_fmha_fwd_splitkv_gfx1100)
    add_gtest_executable(${FMHA_FWD_SPLITKV_GFX1100_TEST}
        test_fmha_fwd_splitkv_gfx1100.cpp)
    get_test_property(${FMHA_FWD_SPLITKV_GFX1100_TEST} LABELS COMMON_LABELS)
    set_tests_properties(${FMHA_FWD_SPLITKV_GFX1100_TEST} PROPERTIES
        LABELS "${COMMON_LABELS};${TEST_NAME};CK_TILE_FMHA_TESTS")
    target_link_libraries(${FMHA_FWD_SPLITKV_GFX1100_TEST}
        PRIVATE ${FMHA_FWD_INSTANCES})
endif()

# Keep the full test matrix in sync with example/ck_tile/01_fmha/CMakeLists.txt.
if(NOT SUPPORTED_GPU_TARGETS MATCHES "gfx9|gfx1[12]")
    return()
endif()

# Pure coordinate/selector tests also cover targets where XCD remap is disabled.
add_gtest_executable(test_ck_tile_fmha_fwd_workgroup_mapping
    test_fmha_fwd_workgroup_mapping.cpp)
get_test_property(test_ck_tile_fmha_fwd_workgroup_mapping LABELS FMHA_MAPPING_COMMON_LABELS)
set_tests_properties(test_ck_tile_fmha_fwd_workgroup_mapping PROPERTIES
    LABELS "${FMHA_MAPPING_COMMON_LABELS};${TEST_NAME};CK_TILE_FMHA_TESTS")

# Host-only mask arithmetic regression; no GPU required, runs on every architecture.
add_gtest_executable(test_ck_tile_fmha_qr_tdm_simplified_ratio_mask
    test_qr_tdm_simplified_ratio_mask.cpp)
get_test_property(test_ck_tile_fmha_qr_tdm_simplified_ratio_mask LABELS RATIO_MASK_COMMON_LABELS)
set_tests_properties(test_ck_tile_fmha_qr_tdm_simplified_ratio_mask PROPERTIES
    LABELS "${RATIO_MASK_COMMON_LABELS};${TEST_NAME};CK_TILE_FMHA_TESTS")

function(add_gtest_fwd test_group)
    set(V_TYPES "fp16" "bf16" "fp8bf16" "fp32" "mxfp8" "mxfp4")
    # fp8/mxfp8bf16 targets and the quantization-scale sweep only have instances on gfx125x.
    # Keep them off every other target so their test time does not grow.
    if(GPU_TARGETS MATCHES "gfx125")
        list(APPEND V_TYPES "fp8" "mxfp8bf16")
    endif()
    if(GPU_TARGETS MATCHES "gfx908|gfx90a" AND NOT CK_USE_FP8_ON_UNSUPPORTED_ARCH)
        # fp8 instances are built for all gfx9, do not test on archs without hardware support
        list(REMOVE_ITEM V_TYPES "fp8bf16")
    endif()
    set(CPP_TYPE_fp16 "FmhaFwdFp16")
    set(CPP_TYPE_bf16 "FmhaFwdBf16")
    set(CPP_TYPE_fp8 "FmhaFwdFp8")
    set(CPP_TYPE_fp8bf16 "FmhaFwdFp8Bf16")
    set(CPP_TYPE_fp32 "FmhaFwdFp32")
    set(CPP_TYPE_mxfp8 "FmhaFwdMxFp8")
    set(CPP_TYPE_mxfp8bf16 "FmhaFwdMxFp8Bf16")
    set(CPP_TYPE_mxfp4 "FmhaFwdMxFp4")

    set(sources)
    if(TARGET ${FMHA_FWD_INSTANCES})
        get_target_property(sources ${FMHA_FWD_INSTANCES} SOURCES)
        message(VERBOSE "${FMHA_FWD_INSTANCES} SOURCES ${sources}")
    endif()

    set(all_tests)
    foreach(type ${V_TYPES})
        set(name "${test_group}_${type}")
        if(NOT sources MATCHES "_${type}_")
            message(STATUS "No FMHA FWD instances for ${type}, skip ${name}")
            continue()
        endif()
        add_gtest_executable(${name} test_fmha_fwd.cpp)
        if(GPU_TARGETS MATCHES "gfx125" AND (type STREQUAL "fp8" OR type STREQUAL "fp8bf16"))
            set_source_files_properties(test_fmha_fwd_sink_exact.cpp PROPERTIES LANGUAGE HIP)
            target_sources(${name} PRIVATE test_fmha_fwd_sink_exact.cpp)
        endif()
        get_test_property(${name} LABELS COMMON_LABELS)
        set_tests_properties(${name} PROPERTIES LABELS "${COMMON_LABELS};${TEST_NAME};${test_group};CK_TILE_FMHA_TESTS")
        # increase timeout limit for fmha_fwd tests to prevent timeout on a slower gfx11 machine
        set_tests_properties(${name} PROPERTIES TIMEOUT 3600)
        target_compile_definitions(${name} PRIVATE DataTypeConfig=${CPP_TYPE_${type}})
        if(GPU_TARGETS MATCHES "gfx125")
            if(type MATCHES "^(fp8|fp8bf16|mxfp8|mxfp8bf16)$")
                target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_NO_LSE)
                if(NOT sources MATCHES "_${type}_[^;]*_bias_")
                    target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_NO_FP8_BIAS)
                endif()
            endif()
            target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_QSCALE_SWEEP)
            target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_GPTOSS_SINK)
        endif()
        target_link_libraries(${name} PRIVATE ${FMHA_FWD_INSTANCES})
        list(APPEND all_tests ${name})
    endforeach()
    message(STATUS "FMHA FWD tests: ${all_tests}")
    add_custom_target(${test_group} DEPENDS ${all_tests})
endfunction()

function(add_gtest_bwd test_group)
    set(V_TYPES "fp16" "bf16" "fp32")
    set(CPP_TYPE_fp16 "FmhaBwdFp16")
    set(CPP_TYPE_bf16 "FmhaBwdBf16")
    set(CPP_TYPE_fp32 "FmhaBwdFp32")

    set(sources)
    if(TARGET ${FMHA_BWD_INSTANCES})
        get_target_property(sources ${FMHA_BWD_INSTANCES} SOURCES)
        message(VERBOSE "${FMHA_BWD_INSTANCES} SOURCES ${sources}")
    endif()

    set(all_tests)
    foreach(type ${V_TYPES})
        set(name "${test_group}_${type}")
        if(NOT sources MATCHES "_${type}_")
            message(STATUS "No FMHA BWD instances for ${type}, skip ${name}")
            continue()
        endif()
        add_gtest_executable(${name} test_fmha_bwd.cpp)
        get_test_property(${name} LABELS COMMON_LABELS)
        set_tests_properties(${name} PROPERTIES LABELS "${COMMON_LABELS};${TEST_NAME};${test_group};CK_TILE_FMHA_TESTS")
        # increase timeout limit for fmha_bwd tests to prevent occasional timeout on slower machines
        set_tests_properties(${name} PROPERTIES TIMEOUT 3600)
        target_compile_definitions(${name} PRIVATE DataTypeConfig=${CPP_TYPE_${type}})
        if(GPU_TARGETS MATCHES "gfx125" AND NOT sources MATCHES "_${type}_[^;]*_dropout")
            target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_NO_DROPOUT)
        endif()
        target_link_libraries(${name} PRIVATE ${FMHA_BWD_INSTANCES})
        list(APPEND all_tests ${name})
    endforeach()
    message(STATUS "FMHA BWD tests: ${all_tests}")
    add_custom_target(${test_group} DEPENDS ${all_tests})
endfunction()


add_gtest_fwd(${TEST_NAME}_fwd)
add_gtest_bwd(${TEST_NAME}_bwd)
add_custom_target(${TEST_NAME} DEPENDS ${TEST_NAME}_fwd ${TEST_NAME}_bwd
    test_ck_tile_fmha_fwd_workgroup_mapping
    test_ck_tile_fmha_qr_tdm_simplified_ratio_mask)

set(FMHA_QR_TDM_TEST_TARGETS)
if(SUPPORTED_GPU_TARGETS MATCHES "gfx125")
    add_gtest_executable(test_ck_tile_fmha_bwd_tdm_padding
        test_fmha_bwd_tdm_padding.cpp
        test_fmha_bwd_tdm_layout.cpp)
    set_tests_properties(test_ck_tile_fmha_bwd_tdm_padding PROPERTIES
        LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")
    add_gtest_executable(test_ck_tile_fmha_qr_tdm_lds_padding
        test_qr_tdm_lds_padding.cpp)
    target_link_libraries(test_ck_tile_fmha_qr_tdm_lds_padding PRIVATE utility)
    # the qr_tdm pipeline folds log2(e) into scale_s and has no exp() fallback
    target_compile_definitions(test_ck_tile_fmha_qr_tdm_lds_padding
        PRIVATE CK_TILE_FMHA_FWD_FAST_EXP2=1)
    set_tests_properties(test_ck_tile_fmha_qr_tdm_lds_padding PROPERTIES
        LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

    add_gtest_executable(test_ck_tile_fmha_qr_tdm_progressive_k_lds
        test_qr_tdm_progressive_k_lds.cpp)
    # the qr_tdm pipeline folds log2(e) into scale_s and has no exp() fallback
    target_compile_definitions(test_ck_tile_fmha_qr_tdm_progressive_k_lds
        PRIVATE CK_TILE_FMHA_FWD_FAST_EXP2=1)
    # The causal pipeline deliberately compares the masked-row -infinity sentinel.
    target_compile_options(test_ck_tile_fmha_qr_tdm_progressive_k_lds PRIVATE -Wno-float-equal)
    set_tests_properties(test_ck_tile_fmha_qr_tdm_progressive_k_lds PROPERTIES
        LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

    add_gtest_executable(test_ck_tile_fmha_qr_tdm_causal_mapping
        test_qr_tdm_causal_mapping.cpp)
    target_compile_definitions(test_ck_tile_fmha_qr_tdm_causal_mapping
        PRIVATE CK_TILE_FMHA_FWD_FAST_EXP2=1)
    set_tests_properties(test_ck_tile_fmha_qr_tdm_causal_mapping PROPERTIES
        LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

    add_gtest_executable(test_ck_tile_fmha_qr_tdm_row_reduce
        test_qr_tdm_row_reduce.cpp)
    target_compile_definitions(test_ck_tile_fmha_qr_tdm_row_reduce
        PRIVATE CK_TILE_FMHA_FWD_FAST_EXP2=1)
    # Hand-derived sums/maxima are exactly representable integers; require exact equality.
    target_compile_options(test_ck_tile_fmha_qr_tdm_row_reduce PRIVATE -Wno-float-equal)
    set_tests_properties(test_ck_tile_fmha_qr_tdm_row_reduce PROPERTIES
        LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

    set(FMHA_QR_TDM_TEST_TARGETS
        test_ck_tile_fmha_bwd_tdm_padding
        test_ck_tile_fmha_qr_tdm_lds_padding
        test_ck_tile_fmha_qr_tdm_progressive_k_lds
        test_ck_tile_fmha_qr_tdm_causal_mapping
        test_ck_tile_fmha_qr_tdm_row_reduce)
endif()

# Scheduled FMHA tests share the existing FMHA gate and umbrella.
set(FMHA_QR_TDM_SCHED_TEST_TARGETS)
if(SUPPORTED_GPU_TARGETS MATCHES "gfx125")
    set(FMHA_QR_TDM_SCHED_GPU_TARGETS ${SUPPORTED_GPU_TARGETS})
    list(FILTER FMHA_QR_TDM_SCHED_GPU_TARGETS INCLUDE REGEX "^gfx125")

    function(add_qr_tdm_sched_gtest target source)
        add_gtest_executable(${target} ${source})
        if(TARGET ${target})
            target_link_libraries(${target} PRIVATE utility)
            target_compile_definitions(${target} PRIVATE CK_TILE_FMHA_FWD_FAST_EXP2=1)
            set_property(TARGET ${target} PROPERTY HIP_ARCHITECTURES
                ${FMHA_QR_TDM_SCHED_GPU_TARGETS})
            get_test_property(${target} LABELS common_labels)
            set_tests_properties(${target} PROPERTIES
                LABELS "${common_labels};${TEST_NAME};CK_TILE_FMHA_TESTS")
            set(FMHA_QR_TDM_SCHED_TEST_TARGETS
                ${FMHA_QR_TDM_SCHED_TEST_TARGETS} ${target} PARENT_SCOPE)
        endif()
    endfunction()

    add_qr_tdm_sched_gtest(test_ck_tile_fmha_qr_tdm_sched_config
        test_qr_tdm_sched_config.cpp)
    add_qr_tdm_sched_gtest(test_ck_tile_fmha_qr_tdm_sched_schedule
        test_qr_tdm_sched_schedule.cpp)

    add_test(NAME test_ck_tile_fmha_qr_tdm_sched_read_first
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_qr_tdm_sched_read_first.py
            --compiler=${CMAKE_HIP_COMPILER}
            --ck-root=${PROJECT_SOURCE_DIR}
            --ck-build=${PROJECT_BINARY_DIR} -v)
    set_tests_properties(test_ck_tile_fmha_qr_tdm_sched_read_first PROPERTIES
        LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS;CK_TILE_FMHA_CODEGEN_TESTS"
        TIMEOUT 180)

    foreach(dtype IN ITEMS bf16 fp16)
        if(TARGET ${FMHA_FWD_INSTANCES})
            set(target test_ck_tile_fmha_qr_tdm_sched_fwd_${dtype})
            add_qr_tdm_sched_gtest(${target} test_qr_tdm_sched_fwd.cpp)
            target_link_libraries(${target} PRIVATE ${FMHA_FWD_INSTANCES})
            if(dtype STREQUAL "fp16")
                target_compile_definitions(${target} PRIVATE DataTypeConfig=FmhaFwdFp16)
            else()
                target_compile_definitions(${target} PRIVATE DataTypeConfig=FmhaFwdBf16)
            endif()
            target_compile_options(${target} PRIVATE -Wno-float-equal)
        endif()
        set(target test_ck_tile_fmha_qr_tdm_sched_layout_${dtype})
        add_qr_tdm_sched_gtest(${target} test_qr_tdm_sched_layout.cpp)
        if(dtype STREQUAL "fp16")
            target_compile_definitions(${target} PRIVATE CK_TILE_FMHA_TDM_V128_TEST_FP16=1)
        endif()
    endforeach()

    add_qr_tdm_sched_gtest(test_ck_tile_fmha_qr_tdm_sched_softmax
        test_qr_tdm_sched_softmax.cpp)
    target_compile_options(test_ck_tile_fmha_qr_tdm_sched_softmax PRIVATE -Wno-float-equal)
    add_qr_tdm_sched_gtest(test_ck_tile_fmha_qr_tdm_sched_fragments
        test_qr_tdm_sched_fragments.cpp)
    target_compile_options(test_ck_tile_fmha_qr_tdm_sched_fragments PRIVATE -Wno-float-equal)

    foreach(geometry IN ITEMS d128_n128 d192_n64 d192_n128)
        if(geometry MATCHES "d128")
            set(head_dim 128)
        else()
            set(head_dim 192)
        endif()
        if(geometry MATCHES "n64$")
            set(tile_n 64)
        else()
            set(tile_n 128)
        endif()
        foreach(dtype IN ITEMS bf16 fp16)
            set(target test_ck_tile_fmha_qr_tdm_sched_sink_${geometry}_${dtype})
            add_qr_tdm_sched_gtest(${target} test_qr_tdm_sched_sink.cpp)
            target_compile_definitions(${target} PRIVATE
                CK_TILE_FMHA_SINK_TEST_HEAD_DIM=${head_dim}
                CK_TILE_FMHA_SINK_TEST_TILE_N=${tile_n})
            if(dtype STREQUAL "fp16")
                target_compile_definitions(${target} PRIVATE CK_TILE_FMHA_SINK_TEST_FP16=1)
            endif()
            target_compile_options(${target} PRIVATE -Wno-float-equal
                -mllvm -amdgpu-expert-scheduling-mode -fgpu-flush-denormals-to-zero)
        endforeach()
    endforeach()
endif()

# The independent arithmetic reference is a host test on every FMHA architecture.
add_gtest_executable(test_ck_tile_fmha_reference test_fmha_reference.cpp)
add_dependencies(${TEST_NAME} test_ck_tile_fmha_reference)
target_compile_options(test_ck_tile_fmha_reference PRIVATE -Wno-float-equal)
get_test_property(test_ck_tile_fmha_reference LABELS FMHA_REFERENCE_COMMON_LABELS)
set_tests_properties(test_ck_tile_fmha_reference PROPERTIES
    LABELS "${FMHA_REFERENCE_COMMON_LABELS};${TEST_NAME};CK_TILE_FMHA_TESTS")
list(APPEND FMHA_QR_TDM_SCHED_TEST_TARGETS test_ck_tile_fmha_reference)
# script/dependency-parser/smart_build_ci.sh force-builds the ninja target
# `${TEST_NAME}` and runs `ctest -R ${TEST_NAME}` whenever the ck_tile FMHA
# example changes. That regex is unanchored, so it also selects this test;
# without the edge below the binary is never built and ctest reports Not Run.
# Keep the umbrella a superset of what the regex matches.
add_dependencies(${TEST_NAME} test_ck_tile_fmha_reference)

# Python integration test for the fmha_fwd codegen path.
#
# Drives the real `generate.py` with a JSON tune-config
# (CK_TILE_FMHA_FWD_CUSTOM_TUNE_CONFIG_FILE) that declares two tiles
# identical in every field except F_occupancy, and asserts that codegen
# emits two distinct .cpp blobs (one with `_o2` suffix, one without).
# This covers both:
#   1. CK_TILE_FMHA_FWD_CUSTOM_TUNE_CONFIG_FILE JSON loading & dynamic
#      factory subclassing.
#   2. Per-occupancy kernel instantiation (kOccupancy_ template parameter)
#      exposed via FmhaFwdTileSize.name symbol suffix.
# Pure Python, no GPU required.
set(FMHA_FWD_TUNE_CONFIG_PY_TEST test_ck_tile_fmha_fwd_tune_config)
add_test(
    NAME ${FMHA_FWD_TUNE_CONFIG_PY_TEST}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_fmha_fwd_tune_config.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(${FMHA_FWD_TUNE_CONFIG_PY_TEST}
    PROPERTIES LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

# Codegen tests for the per-architecture FMHA BWD decode pipeline selection:
# gfx950 must stay off the TDM decode pipeline (it has no tensor loads), gfx1250
# must take it, and the two trailing problem-template flags must be emitted in
# the declared order -- swapping them compiles and silently picks the wrong
# pipeline. Pure Python, no GPU required.
set(FMHA_BWD_CODEGEN_PY_TEST test_ck_tile_fmha_bwd_codegen)
add_test(
    NAME ${FMHA_BWD_CODEGEN_PY_TEST}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_fmha_bwd_codegen.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(${FMHA_BWD_CODEGEN_PY_TEST}
    PROPERTIES LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

# Generated FMHA sources must default to the same bf16 rounding as the CMake targets,
# so builds that only run generate.py do not truncate. No GPU required.
add_test(
    NAME test_ck_tile_fmha_bf16_rounding_codegen
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_fmha_bf16_rounding_codegen.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(test_ck_tile_fmha_bf16_rounding_codegen PROPERTIES
    LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS;CK_TILE_FMHA_CODEGEN_TESTS")

# Codegen and compiled host-dispatch regression tests require no GPU.
add_test(
    NAME test_ck_tile_fmha_fwd_codegen
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_fmha_fwd_codegen.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(test_ck_tile_fmha_fwd_codegen PROPERTIES
    LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS;CK_TILE_FMHA_CODEGEN_TESTS")

# Umbrella target to build and run all ck_tile fmha tests
# Usage: ninja ck_tile_fmha_tests
add_custom_target(ck_tile_fmha_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -C ${CMAKE_CFG_INTDIR} -L "CK_TILE_FMHA_TESTS"
    DEPENDS ${TEST_NAME} ${FMHA_QR_TDM_TEST_TARGETS} ${FMHA_QR_TDM_SCHED_TEST_TARGETS}
        test_ck_tile_fmha_fwd_workgroup_mapping
        test_ck_tile_fmha_qr_tdm_simplified_ratio_mask
    USES_TERMINAL
    COMMENT "Running all ck_tile fmha tests..."
)
