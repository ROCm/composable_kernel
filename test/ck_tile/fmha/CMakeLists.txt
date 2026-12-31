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
            # the head dims of the instance list (--optdim) the suites register cases by
            foreach(hdim 96 128 160 256 512)
                if(sources MATCHES "fmha_fwd_d${hdim}_${type}_")
                    target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_HAS_D${hdim})
                endif()
            endforeach()
            if(type MATCHES "^(fp8|fp8bf16|mxfp8|mxfp8bf16)$")
                target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_NO_LSE)
                if(NOT sources MATCHES "_${type}_[^;]*_bias_")
                    target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_NO_FP8_BIAS)
                endif()
                # The head dims this build has FP8's per-head and block descales at; the tests
                # skip the two scale kinds at the other head dims.
                if(type MATCHES "^(fp8|fp8bf16)$")
                    foreach(scale perhead blockscale)
                        string(REGEX MATCHALL "fmha_fwd_d[0-9]+_${type}_[^;]*_${scale}_"
                               scale_sources "${sources}")
                        set(scale_hdims "")
                        foreach(scale_source ${scale_sources})
                            string(REGEX REPLACE "^fmha_fwd_d([0-9]+)_.*$" "\\1"
                                   scale_hdim "${scale_source}")
                            list(APPEND scale_hdims ${scale_hdim})
                        endforeach()
                        list(REMOVE_DUPLICATES scale_hdims)
                        if(NOT scale_hdims)
                            # Every test of the scale kind would skip. The default instance
                            # list has to build it; a caller's own filter, head dims or receipt
                            # may not.
                            if(FMHA_FWD_INSTANCE_FILTER STREQUAL "" AND FMHA_FWD_OPTDIM STREQUAL ""
                               AND FMHA_FWD_CODEGEN_RECEIPT EQUAL 0)
                                message(FATAL_ERROR
                                        "${name}: no ${type} ${scale} FMHA FWD instances "
                                        "in the default instance list")
                            else()
                                message(WARNING "${name}: no ${type} ${scale} FMHA FWD instances, "
                                        "its ${scale} tests skip")
                            endif()
                        endif()
                        list(JOIN scale_hdims "," scale_hdims_arg)
                        string(TOUPPER ${scale} scale_name)
                        target_compile_definitions(${name} PRIVATE
                            CK_TILE_TEST_FMHA_FP8_${scale_name}_HDIMS=${scale_hdims_arg})
                    endforeach()
                endif()
            endif()
            # The head dims with normal forward instances in this build; the tests skip the others.
            string(REGEX MATCHALL "(^|[;/])fmha_fwd_d[0-9]+_${type}_" built_sources "${sources}")
            set(built_hdims "")
            foreach(built_source ${built_sources})
                string(REGEX REPLACE "^.*fmha_fwd_d([0-9]+)_.*$" "\\1" built_hdim "${built_source}")
                list(APPEND built_hdims ${built_hdim})
            endforeach()
            list(REMOVE_DUPLICATES built_hdims)
            list(JOIN built_hdims "," built_hdims_arg)
            target_compile_definitions(${name} PRIVATE CK_TILE_TEST_FMHA_BUILT_HDIMS=${built_hdims_arg})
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
# When the ck_tile FMHA example changes, script/dependency-parser/smart_build_ci.sh
# selects the ninja target `${TEST_NAME}` to build and `${TEST_NAME}` as the ctest
# regex to run. That regex is unanchored, so it matches every test named
# `${TEST_NAME}_*`; a matched test the umbrella does not build reports Not Run.
# Keep the umbrella a superset of what the regex matches.
add_custom_target(${TEST_NAME} DEPENDS ${TEST_NAME}_fwd ${TEST_NAME}_bwd
    test_ck_tile_fmha_fwd_workgroup_mapping
    test_ck_tile_fmha_qr_tdm_simplified_ratio_mask)
if(TARGET test_ck_tile_fmha_fwd_splitkv_gfx1100)
    add_dependencies(${TEST_NAME} test_ck_tile_fmha_fwd_splitkv_gfx1100)
endif()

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
    add_dependencies(${TEST_NAME} ${FMHA_QR_TDM_TEST_TARGETS})
endif()

# Scheduled FMHA tests share the existing FMHA gate and umbrella.
set(FMHA_QR_TDM_SCHED_TEST_TARGETS)
if(SUPPORTED_GPU_TARGETS MATCHES "gfx125")
    set(FMHA_QR_TDM_SCHED_GPU_TARGETS ${SUPPORTED_GPU_TARGETS})
    list(FILTER FMHA_QR_TDM_SCHED_GPU_TARGETS INCLUDE REGEX "^gfx125")
    set(FMHA_QR_TDM_SCHED_ASM_GPU_TARGETS ${FMHA_QR_TDM_SCHED_GPU_TARGETS})
    list(FILTER FMHA_QR_TDM_SCHED_ASM_GPU_TARGETS INCLUDE REGEX "^gfx1250(-strict)?(:|$)")
    list(LENGTH FMHA_QR_TDM_SCHED_GPU_TARGETS _num_sched_gpu_targets)
    list(LENGTH FMHA_QR_TDM_SCHED_ASM_GPU_TARGETS _num_sched_asm_gpu_targets)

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
            # The ctest name matches `-R ${TEST_NAME}`; see the note at the umbrella above.
            add_dependencies(${TEST_NAME} ${target})
            set(FMHA_QR_TDM_SCHED_TEST_TARGETS
                ${FMHA_QR_TDM_SCHED_TEST_TARGETS} ${target} PARENT_SCOPE)
        endif()
    endfunction()

    # Pure host test: page-table address arithmetic, no GPU needed.
    add_gtest_executable(test_ck_tile_fmha_tdm_page_tracker test_tdm_page_tracker.cpp)
    if(TARGET test_ck_tile_fmha_tdm_page_tracker)
        target_include_directories(test_ck_tile_fmha_tdm_page_tracker
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        # Keep the labels add_gtest_executable set (SMOKE_TEST): LABELS replaces the list.
        get_test_property(test_ck_tile_fmha_tdm_page_tracker LABELS common_labels)
        set_tests_properties(test_ck_tile_fmha_tdm_page_tracker PROPERTIES
            LABELS "${common_labels};${TEST_NAME};CK_TILE_FMHA_TESTS")
        list(APPEND FMHA_QR_TDM_SCHED_TEST_TARGETS test_ck_tile_fmha_tdm_page_tracker)
        # script/dependency-parser/smart_build_ci.sh force-builds the ninja
        # target `${TEST_NAME}` and runs `ctest -R ${TEST_NAME}` with an
        # unanchored regex that also selects this test; without the edge
        # below the binary is never built and ctest reports Not Run.
        add_dependencies(${TEST_NAME} test_ck_tile_fmha_tdm_page_tracker)
    endif()

    # Pure host test: fmha_fwd_pagedkv_tdm_sched_applicable is a plain bool function, no GPU
    # needed. ${PROJECT_SOURCE_DIR} (for the "example/ck_tile/01_fmha/fmha_fwd.hpp" include)
    # is already on the include path globally, see test/CMakeLists.txt.
    add_gtest_executable(test_ck_tile_fmha_qr_tdm_sched_paged_gate
        test_qr_tdm_sched_paged_gate.cpp)
    if(TARGET test_ck_tile_fmha_qr_tdm_sched_paged_gate)
        get_test_property(test_ck_tile_fmha_qr_tdm_sched_paged_gate LABELS common_labels)
        set_tests_properties(test_ck_tile_fmha_qr_tdm_sched_paged_gate PROPERTIES
            LABELS "${common_labels};${TEST_NAME};CK_TILE_FMHA_TESTS")
        list(APPEND FMHA_QR_TDM_SCHED_TEST_TARGETS test_ck_tile_fmha_qr_tdm_sched_paged_gate)
        add_dependencies(${TEST_NAME} test_ck_tile_fmha_qr_tdm_sched_paged_gate)
    endif()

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

    # Check GenericAttentionMask compatibility across pipeline paths with one blob
    # per path (device -fsyntax-only, no GPU); numerical coverage is separate below.
    list(GET FMHA_QR_TDM_SCHED_GPU_TARGETS 0 FMHA_QR_TDM_SCHED_FIRST_GPU_TARGET)
    if(_num_sched_asm_gpu_targets GREATER 0)
        list(GET FMHA_QR_TDM_SCHED_ASM_GPU_TARGETS 0 FMHA_QR_TDM_SCHED_CODEGEN_GPU_TARGET)
    else()
        set(FMHA_QR_TDM_SCHED_CODEGEN_GPU_TARGET ${FMHA_QR_TDM_SCHED_FIRST_GPU_TARGET})
    endif()
    # The blobs need the configure-level GPU feature macros (CK_USE_GFX1250, CK_TILE_USE_WMMA, ...).
    get_directory_property(FMHA_QR_TDM_SCHED_DEFINITIONS COMPILE_DEFINITIONS)
    string(REPLACE ";" "\n" FMHA_QR_TDM_SCHED_DEFINITIONS "${FMHA_QR_TDM_SCHED_DEFINITIONS}")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/qr_tdm_sched_generic_mask_defines.txt
        "${FMHA_QR_TDM_SCHED_DEFINITIONS}\n")
    add_test(NAME test_ck_tile_fmha_qr_tdm_sched_generic_mask
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/test_qr_tdm_sched_generic_mask.py
            --compiler=${CMAKE_HIP_COMPILER}
            --ck-root=${PROJECT_SOURCE_DIR}
            --ck-build=${PROJECT_BINARY_DIR}
            --gpu-target=${FMHA_QR_TDM_SCHED_CODEGEN_GPU_TARGET}
            --defines-file=${CMAKE_CURRENT_BINARY_DIR}/qr_tdm_sched_generic_mask_defines.txt -v)
    set_tests_properties(test_ck_tile_fmha_qr_tdm_sched_generic_mask PROPERTIES
        LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS;CK_TILE_FMHA_CODEGEN_TESTS"
        TIMEOUT 1200)

    # Numerical coverage uses the actual generated generic specializations and
    # dispatcher, with the same compiler options as production. Keep these libraries
    # separate from the default simplified-mask forward instances. Each set has its own
    # generated fmha_fwd() API, so each set links into its own test executable.
    if(TARGET ${FMHA_FWD_INSTANCES})
        set(generic_fwd_example ${PROJECT_SOURCE_DIR}/example/ck_tile/01_fmha)
        file(GLOB_RECURSE generic_fwd_codegen_scripts CONFIGURE_DEPENDS
            ${generic_fwd_example}/codegen/*.py)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            ${generic_fwd_example}/generate.py ${generic_fwd_codegen_scripts})
        get_target_property(generic_fwd_private_options ${FMHA_FWD_INSTANCES} COMPILE_OPTIONS)
        get_target_property(generic_fwd_interface_options ${FMHA_FWD_INSTANCES}
            INTERFACE_COMPILE_OPTIONS)
        # Production applies the RDNA BF16 conversion definition per source.
        get_target_property(production_fwd_blobs ${FMHA_FWD_INSTANCES} SOURCES)
        foreach(blob IN LISTS production_fwd_blobs)
            if(blob MATCHES "_gfx125\\.cpp$")
                get_source_file_property(generic_fwd_definitions ${blob}
                    TARGET_DIRECTORY ${FMHA_FWD_INSTANCES} COMPILE_DEFINITIONS)
                break()
            endif()
        endforeach()
        include(${generic_fwd_example}/cmake/fmha_fwd_source_flags.cmake)

        # Generates the -m generic blobs matching filter into ${name}/ and builds them as the
        # OBJECT library test_${name}_instances; expected_blobs counts the kernels plus the API.
        function(add_qr_tdm_sched_generic_fwd_instances name description optdim filter
                 expected_blobs)
            set(dir ${CMAKE_CURRENT_BINARY_DIR}/${name})
            set(list_file ${dir}/fwd_blob_list.txt)
            set(codegen_args
                ${generic_fwd_example}/generate.py
                --targets ${FMHA_QR_TDM_SCHED_CODEGEN_GPU_TARGET}
                --api fwd --optdim ${optdim} -m generic --filter ${filter})
            file(MAKE_DIRECTORY ${dir})
            execute_process(
                COMMAND ${Python3_EXECUTABLE} ${codegen_args} --list_blobs ${list_file}
                RESULT_VARIABLE result)
            if(NOT result EQUAL 0)
                message(FATAL_ERROR "Failed to list ${description} forward test instances")
            endif()
            file(STRINGS ${list_file} blobs)
            list(LENGTH blobs blob_count)
            if(NOT blob_count EQUAL expected_blobs)
                message(FATAL_ERROR
                    "Expected ${expected_blobs} ${description} blobs (kernels and API), got ${blob_count}")
            endif()
            add_custom_command(
                OUTPUT ${blobs}
                COMMAND ${Python3_EXECUTABLE} ${codegen_args} --output_dir ${dir}
                DEPENDS ${generic_fwd_example}/generate.py ${generic_fwd_codegen_scripts}
                VERBATIM)
            set_source_files_properties(${blobs} PROPERTIES LANGUAGE HIP)
            set(instances test_${name}_instances)
            add_library(${instances} OBJECT EXCLUDE_FROM_ALL ${blobs})
            target_include_directories(${instances} PRIVATE ${generic_fwd_example})
            set_property(TARGET ${instances} PROPERTY HIP_ARCHITECTURES
                ${FMHA_QR_TDM_SCHED_GPU_TARGETS})
            if(generic_fwd_private_options)
                target_compile_options(${instances} PRIVATE ${generic_fwd_private_options})
            endif()
            if(generic_fwd_interface_options)
                target_compile_options(${instances} INTERFACE ${generic_fwd_interface_options})
            endif()
            foreach(blob IN LISTS blobs)
                get_filename_component(blob_name ${blob} NAME)
                if(blob_name MATCHES "_gfx125\\.cpp$" AND generic_fwd_definitions)
                    set_property(SOURCE ${blob} APPEND PROPERTY COMPILE_DEFINITIONS
                        ${generic_fwd_definitions})
                endif()
                ck_tile_fmha_fwd_get_source_compile_options(${blob_name} source_options)
                set_property(SOURCE ${blob} APPEND PROPERTY COMPILE_OPTIONS ${source_options})
            endforeach()
        endfunction()

        # All 80 masked (mc/mg) M128 C++ qr_tdm_sched kernels across D64 (128x128 npad/pssk mc,
        # 128x64 npad/pssk mc/mg, o3), D128 (128x128 mc/mg o1), and D192 (128x128 mc o1, 128x96
        # mc o2, 128x64 mc/mg o2) plus, when gfx1250 is targeted, 48 D128 qr_tdm_asm kernels
        # (128x128 o2/o2_hc4 mc + 128x256 o1/o1_hc4 mc/nmask) x BF16/FP16 x LSE off/on, plus the
        # generated API (129 blobs with gfx1250 qr_tdm_asm, 81 without).
        if(_num_sched_asm_gpu_targets GREATER 0)
            set(_generic_m128_expected_blobs 129)
        else()
            set(_generic_m128_expected_blobs 81)
        endif()
        add_qr_tdm_sched_generic_fwd_instances(qr_tdm_sched_generic_fwd
            "generic M128" "64,128,192"
            "fmha_fwd_d*_*_*_b128x*_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o*_qr_tdm_sched_vr_*_nlogits_nbias_m[cg]_*_ndropout_nskip_nqscale_ntrload_nsink|fmha_fwd_d128_*_*_b128x*_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o*_qr_tdm_asm_vr_*_nlogits_nbias_m[cg]_*_ndropout_nskip_nqscale_ntrload_nsink|fmha_fwd_d128_*_*_b128x256x32x128x32x128_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o1*_qr_tdm_asm_vr_*_nlogits_nbias_nmask_*_ndropout_nskip_nqscale_ntrload_nsink"
            ${_generic_m128_expected_blobs})
        # All group-mode M64 tiles across D64 (64x128, 64x256 mc), D128 (64x128 mc/mg, 64x256 mc),
        # and D192 (64x64, 64x128 mc), x BF16/FP16 x LSE off/on (28 kernels), plus the D128
        # group-mode qr_tdm_pingpong mc fallbacks (64x64, and the head-padded 128x64) x
        # BF16/FP16 x LSE off/on (8 kernels) and the generated API.
        add_qr_tdm_sched_generic_fwd_instances(qr_tdm_sched_generic_m64_fwd
            "generic group M64" "64,128,192"
            "fmha_fwd_d*_*_group_b64x*_r4x1x1_r4x1x1_w16x16x32_w16x16x32_o*_qr_tdm_sched_vr_*_nlogits_nbias_m[cg]_*_ndropout_nskip_nqscale_ntrload_nsink|fmha_fwd_d128_*_group_b64x64x32x128x32x128_r4x1x1_r4x1x1_w16x16x32_w16x16x32_qr_tdm_pingpong_vr_pssk_nlogits_nbias_mc_*_ndropout_nskip_nqscale_ntrload_sp64_nsink|fmha_fwd_d128_*_group_b128x*_r4x1x1_r4x1x1_w16x16x32_w16x16x32_qr_tdm_pingpong_vr_pssk*_nlogits_nbias_mc_*_ndropout_nskip_nqscale_ntrload_sp64_vbs128_nsink"
            37)
    endif()

    set(FMHA_QR_TDM_SCHED_RESOURCE_TARGETS)
    set(FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS)
    set(FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS)
    set(FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS)
    set(FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS)
    set(_prod_sched_kernel_count 1)
    set(_prod_sched_non_asm_count 1)
    set(_prod_sched_d128_512_count 0)
    set(_prod_sched_m128n256_asm_count 0)
    set(_prod_sched_m128n128_asm_count 0)
    if(DEFINED production_fwd_blobs)
        set(_prod_sched_blobs ${production_fwd_blobs})
        list(FILTER _prod_sched_blobs INCLUDE REGEX "_qr_tdm_(sched|asm)_.*_gfx125\\.cpp$")
        list(LENGTH _prod_sched_blobs _prod_sched_kernel_count)
        set(_prod_sched_d128_512_blobs ${_prod_sched_blobs})
        list(FILTER _prod_sched_d128_512_blobs INCLUDE REGEX
            "_d128_.*_b(128|64)x128x32x128x32x128_.*_o1_qr_tdm_sched_")
        list(LENGTH _prod_sched_d128_512_blobs _prod_sched_d128_512_count)
        set(_prod_sched_m128n256_asm_blobs ${_prod_sched_blobs})
        list(FILTER _prod_sched_m128n256_asm_blobs INCLUDE REGEX
            "_d128_.*_b128x256x32x128x32x128_.*_o1(_hc4)?_qr_tdm_asm_")
        list(LENGTH _prod_sched_m128n256_asm_blobs _prod_sched_m128n256_asm_count)
        set(_prod_sched_m128n128_asm_blobs ${_prod_sched_blobs})
        list(FILTER _prod_sched_m128n128_asm_blobs INCLUDE REGEX
            "_d128_.*_b128x128x32x128x32x128_.*_o2(_hc4)?_qr_tdm_asm_")
        list(LENGTH _prod_sched_m128n128_asm_blobs _prod_sched_m128n128_asm_count)
        math(EXPR _prod_sched_non_asm_count
             "${_prod_sched_kernel_count} - ${_prod_sched_m128n256_asm_count} - ${_prod_sched_m128n128_asm_count}")
    endif()
    foreach(dtype IN ITEMS bf16 fp16)
        set(window_target test_ck_tile_fmha_qr_tdm_bhsd_window_${dtype})
        add_qr_tdm_sched_gtest(${window_target} test_qr_tdm_bhsd_window.cpp)
        if(TARGET ${window_target})
            if(dtype STREQUAL "fp16")
                target_compile_definitions(${window_target} PRIVATE CK_TILE_FMHA_BHSD_WINDOW_FP16=1)
            endif()
            target_compile_options(${window_target} PRIVATE -Wno-float-equal
                "SHELL:-mllvm -amdgpu-expert-scheduling-mode"
                "SHELL:-mllvm -structurizecfg-skip-uniform-regions"
                -fgpu-flush-denormals-to-zero)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_TARGETS ${window_target})
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS 2)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS 2)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS 0)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS 0)
        endif()
        if(TARGET ${FMHA_FWD_INSTANCES})
            if(production_fwd_blobs MATCHES "_${dtype}_" AND _prod_sched_kernel_count GREATER 0)
                set(target test_ck_tile_fmha_qr_tdm_sched_fwd_${dtype})
                add_qr_tdm_sched_gtest(${target} test_qr_tdm_sched_fwd.cpp)
                if(TARGET ${target})
                    target_link_libraries(${target} PRIVATE ${FMHA_FWD_INSTANCES})
                    if(dtype STREQUAL "fp16")
                        target_compile_definitions(${target} PRIVATE DataTypeConfig=FmhaFwdFp16)
                    else()
                        target_compile_definitions(${target} PRIVATE DataTypeConfig=FmhaFwdBf16)
                    endif()
                    target_compile_options(${target} PRIVATE -Wno-float-equal)
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_TARGETS ${target})
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS
                        ${_prod_sched_non_asm_count})
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS
                        ${_prod_sched_d128_512_count})
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS
                        ${_prod_sched_m128n256_asm_count})
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS
                        ${_prod_sched_m128n128_asm_count})
                endif()
            endif()

            foreach(suite IN ITEMS generic generic_m64)
                set(target test_ck_tile_fmha_qr_tdm_sched_${suite}_fwd_${dtype})
                add_qr_tdm_sched_gtest(${target} test_qr_tdm_sched_${suite}_fwd.cpp)
                if(TARGET ${target})
                    target_link_libraries(${target} PRIVATE
                        test_qr_tdm_sched_${suite}_fwd_instances)
                    if(dtype STREQUAL "fp16")
                        target_compile_definitions(${target} PRIVATE DataTypeConfig=FmhaFwdFp16)
                    else()
                        target_compile_definitions(${target} PRIVATE DataTypeConfig=FmhaFwdBf16)
                    endif()
                    set_tests_properties(${target} PROPERTIES TIMEOUT 300)
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_TARGETS ${target})
                    if(suite STREQUAL "generic")
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS 80)
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS 16)
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS 32)
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS 16)
                    else()
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS 28)
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS 8)
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS 0)
                        list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS 0)
                    endif()
                endif()
            endforeach()
        endif()
        set(target test_ck_tile_fmha_qr_tdm_sched_layout_${dtype})
        add_qr_tdm_sched_gtest(${target} test_qr_tdm_sched_layout.cpp)
        if(TARGET ${target} AND dtype STREQUAL "fp16")
            target_compile_definitions(${target} PRIVATE CK_TILE_FMHA_TDM_V128_TEST_FP16=1)
        endif()
    endforeach()

    # Built like the generated qr_pagedkv_tdm_sched blobs (expert scheduling mode, denormal
    # flush), which the default gfx125x build does not compile.
    foreach(dtype IN ITEMS bf16 fp16)
        set(target test_ck_tile_fmha_qr_tdm_sched_paged_${dtype})
        add_qr_tdm_sched_gtest(${target} test_qr_tdm_sched_paged.cpp)
        if(TARGET ${target})
            # Same edge as test_ck_tile_fmha_tdm_page_tracker above.
            add_dependencies(${TEST_NAME} ${target})
            target_compile_options(${target} PRIVATE -Wno-float-equal
                "SHELL:-mllvm -amdgpu-expert-scheduling-mode"
                "SHELL:-mllvm -structurizecfg-skip-uniform-regions"
                -fgpu-flush-denormals-to-zero)
            if(dtype STREQUAL "fp16")
                target_compile_definitions(${target} PRIVATE
                    CK_TILE_FMHA_QR_TDM_SCHED_PAGED_TEST_FP16=1)
            endif()
        endif()
    endforeach()

    add_qr_tdm_sched_gtest(test_ck_tile_fmha_qr_tdm_sched_softmax
        test_qr_tdm_sched_softmax.cpp)
    if(TARGET test_ck_tile_fmha_qr_tdm_sched_softmax)
        target_compile_options(test_ck_tile_fmha_qr_tdm_sched_softmax PRIVATE -Wno-float-equal)
    endif()
    add_qr_tdm_sched_gtest(test_ck_tile_fmha_qr_tdm_sched_fragments
        test_qr_tdm_sched_fragments.cpp)
    if(TARGET test_ck_tile_fmha_qr_tdm_sched_fragments)
        target_compile_options(test_ck_tile_fmha_qr_tdm_sched_fragments PRIVATE -Wno-float-equal)
    endif()

    # the split-kv pingpong pipeline's dynamic Q quantization, under the instances' denormal flush
    add_qr_tdm_sched_gtest(test_ck_tile_fmha_fwd_dynq_quant test_fmha_fwd_dynq_quant.cpp)
    target_compile_options(test_ck_tile_fmha_fwd_dynq_quant PRIVATE -Wno-float-equal
        -fgpu-flush-denormals-to-zero)
    add_dependencies(${TEST_NAME} test_ck_tile_fmha_fwd_dynq_quant)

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
            if(TARGET ${target})
                target_compile_definitions(${target} PRIVATE
                    CK_TILE_FMHA_SINK_TEST_HEAD_DIM=${head_dim}
                    CK_TILE_FMHA_SINK_TEST_TILE_N=${tile_n})
                if(dtype STREQUAL "fp16")
                    target_compile_definitions(${target} PRIVATE CK_TILE_FMHA_SINK_TEST_FP16=1)
                endif()
                target_compile_options(${target} PRIVATE -Wno-float-equal
                    "SHELL:-mllvm -amdgpu-expert-scheduling-mode"
                    "SHELL:-mllvm -structurizecfg-skip-uniform-regions"
                    -fgpu-flush-denormals-to-zero)
                list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_TARGETS ${target})
                list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS 1)
                if(geometry STREQUAL "d128_n128")
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS 1)
                else()
                    list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS 0)
                endif()
                list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS 0)
                list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS 0)
            endif()
        endforeach()
    endforeach()

    # Fast standalone SMOKE_TEST targets covering both gfx1250 qr_tdm_asm mainloops (M128xN128
    # occ=2 and M128xN256 occ=1) plus their ELF VGPR/LDS/ISA gates without pulling REGRESSION_TESTS.
    # Split per tile so compile flags match production (fmha_fwd_source_flags.cmake applies
    # -structurizecfg-skip-uniform-regions only to b128x128, not b128x256).
    if(_num_sched_asm_gpu_targets GREATER 0)
        set(asm_smoke_n128_target test_ck_tile_fmha_qr_tdm_asm_m128n128_smoke)
        add_qr_tdm_sched_gtest(${asm_smoke_n128_target} test_qr_tdm_asm_smoke.cpp)
        if(TARGET ${asm_smoke_n128_target})
            set_property(TARGET ${asm_smoke_n128_target} PROPERTY HIP_ARCHITECTURES
                ${FMHA_QR_TDM_SCHED_ASM_GPU_TARGETS})
            target_compile_definitions(${asm_smoke_n128_target} PRIVATE
                CK_TILE_TEST_QR_TDM_ASM_SMOKE_N=128)
            target_compile_options(${asm_smoke_n128_target} PRIVATE -Wno-float-equal
                "SHELL:-mllvm -amdgpu-expert-scheduling-mode"
                "SHELL:-mllvm -structurizecfg-skip-uniform-regions"
                -fgpu-flush-denormals-to-zero)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_TARGETS ${asm_smoke_n128_target})
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS 0)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS 0)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS 0)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS 1)
        endif()

        set(asm_smoke_n256_target test_ck_tile_fmha_qr_tdm_asm_m128n256_smoke)
        add_qr_tdm_sched_gtest(${asm_smoke_n256_target} test_qr_tdm_asm_smoke.cpp)
        if(TARGET ${asm_smoke_n256_target})
            set_property(TARGET ${asm_smoke_n256_target} PROPERTY HIP_ARCHITECTURES
                ${FMHA_QR_TDM_SCHED_ASM_GPU_TARGETS})
            target_compile_definitions(${asm_smoke_n256_target} PRIVATE
                CK_TILE_TEST_QR_TDM_ASM_SMOKE_N=256)
            target_compile_options(${asm_smoke_n256_target} PRIVATE -Wno-float-equal
                "SHELL:-mllvm -amdgpu-expert-scheduling-mode"
                -fgpu-flush-denormals-to-zero)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_TARGETS ${asm_smoke_n256_target})
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS 0)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS 0)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS 1)
            list(APPEND FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS 0)
        endif()
    endif()

    if(FMHA_QR_TDM_SCHED_RESOURCE_TARGETS)
        get_filename_component(_hip_llvm_bin_dir "${CMAKE_HIP_COMPILER}" DIRECTORY)
        get_filename_component(_cxx_llvm_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        set(_llvm_tool_hints
            "${_hip_llvm_bin_dir}"
            "${_cxx_llvm_bin_dir}"
            "${_hip_llvm_bin_dir}/../llvm/bin"
            "${_cxx_llvm_bin_dir}/../llvm/bin")
        if(DEFINED ROCM_PATH AND NOT "${ROCM_PATH}" STREQUAL "")
            list(APPEND _llvm_tool_hints "${ROCM_PATH}/llvm/bin")
        endif()
        list(APPEND _llvm_tool_hints "/opt/rocm/llvm/bin")
        find_program(CK_LLVM_OBJDUMP llvm-objdump
            HINTS ${_llvm_tool_hints} NO_DEFAULT_PATH)
        if(NOT CK_LLVM_OBJDUMP)
            find_program(CK_LLVM_OBJDUMP llvm-objdump REQUIRED)
        endif()
        find_program(CK_LLVM_READELF llvm-readelf
            HINTS ${_llvm_tool_hints} NO_DEFAULT_PATH)
        if(NOT CK_LLVM_READELF)
            find_program(CK_LLVM_READELF llvm-readelf REQUIRED)
        endif()
        foreach(_sched_target _sched_min_non_asm_per_arch _sched_min_d128_512_per_arch
                _sched_min_m128n256_asm_per_arch _sched_min_m128n128_asm_per_arch IN ZIP_LISTS
                FMHA_QR_TDM_SCHED_RESOURCE_TARGETS
                FMHA_QR_TDM_SCHED_RESOURCE_MIN_NON_ASM_KERNELS
                FMHA_QR_TDM_SCHED_RESOURCE_MIN_D128_512_KERNELS
                FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N256_ASM_KERNELS
                FMHA_QR_TDM_SCHED_RESOURCE_MIN_M128N128_ASM_KERNELS)
            math(EXPR _sched_expected_min
                 "${_sched_min_non_asm_per_arch} * ${_num_sched_gpu_targets} + (${_sched_min_m128n256_asm_per_arch} + ${_sched_min_m128n128_asm_per_arch}) * ${_num_sched_asm_gpu_targets}")
            math(EXPR _sched_expected_min_d128_512
                 "${_sched_min_d128_512_per_arch} * ${_num_sched_gpu_targets}")
            math(EXPR _sched_expected_min_m128n256_asm
                 "${_sched_min_m128n256_asm_per_arch} * ${_num_sched_asm_gpu_targets}")
            math(EXPR _sched_expected_min_m128n128_asm
                 "${_sched_min_m128n128_asm_per_arch} * ${_num_sched_asm_gpu_targets}")
            # Enforce zero scratch/spills and occupancy VGPR budgets at link time so selective PR
            # builds (including header-only include/ck_tile/ops/fmha/** changes) fail immediately.
            add_custom_command(TARGET ${_sched_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND}
                    -DTEST_BINARY=$<TARGET_FILE:${_sched_target}>
                    -DLLVM_OBJDUMP=${CK_LLVM_OBJDUMP}
                    -DLLVM_READELF=${CK_LLVM_READELF}
                    -DEXPECTED_MIN_KERNELS=${_sched_expected_min}
                    -DEXPECTED_MIN_D128_512_KERNELS=${_sched_expected_min_d128_512}
                    -DEXPECTED_MIN_M128N256_ASM_KERNELS=${_sched_expected_min_m128n256_asm}
                    -DEXPECTED_MIN_M128N128_ASM_KERNELS=${_sched_expected_min_m128n128_asm}
                    -DDELETE_ON_FAILURE=ON
                    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/${_sched_target}_postbuild_resources
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_qr_tdm_sched_resources.cmake
                COMMENT "Checking qr_tdm_sched VGPR/scratch resources on ${_sched_target}"
                VERBATIM)
            set(_sched_check "${_sched_target}_resources")
            if("${_sched_target}" IN_LIST REGRESSION_TESTS)
                set(_sched_stage_label "REGRESSION_TEST")
            else()
                set(_sched_stage_label "SMOKE_TEST")
            endif()
            add_test(NAME ${_sched_check}
                COMMAND ${CMAKE_COMMAND}
                    -DTEST_BINARY=$<TARGET_FILE:${_sched_target}>
                    -DLLVM_OBJDUMP=${CK_LLVM_OBJDUMP}
                    -DLLVM_READELF=${CK_LLVM_READELF}
                    -DEXPECTED_MIN_KERNELS=${_sched_expected_min}
                    -DEXPECTED_MIN_D128_512_KERNELS=${_sched_expected_min_d128_512}
                    -DEXPECTED_MIN_M128N256_ASM_KERNELS=${_sched_expected_min_m128n256_asm}
                    -DEXPECTED_MIN_M128N128_ASM_KERNELS=${_sched_expected_min_m128n128_asm}
                    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/${_sched_target}_resources
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_qr_tdm_sched_resources.cmake)
            set_tests_properties(${_sched_check} PROPERTIES
                LABELS "${_sched_stage_label};${TEST_NAME};CK_TILE_FMHA_TESTS")
        endforeach()
    endif()
endif()

# The independent arithmetic reference is a host test on every FMHA architecture.
add_gtest_executable(test_ck_tile_fmha_reference test_fmha_reference.cpp)
add_dependencies(${TEST_NAME} test_ck_tile_fmha_reference)
target_compile_options(test_ck_tile_fmha_reference PRIVATE -Wno-float-equal)
get_test_property(test_ck_tile_fmha_reference LABELS FMHA_REFERENCE_COMMON_LABELS)
set_tests_properties(test_ck_tile_fmha_reference PROPERTIES
    LABELS "${FMHA_REFERENCE_COMMON_LABELS};${TEST_NAME};CK_TILE_FMHA_TESTS")
list(APPEND FMHA_QR_TDM_SCHED_TEST_TARGETS test_ck_tile_fmha_reference)

# Host test of the simplified attention mask's edge-tile check for partial query tiles.
add_gtest_executable(test_ck_tile_fmha_mask_edge_tile test_fmha_mask_edge_tile.cpp)
add_dependencies(${TEST_NAME} test_ck_tile_fmha_mask_edge_tile)
get_test_property(test_ck_tile_fmha_mask_edge_tile LABELS FMHA_MASK_COMMON_LABELS)
set_tests_properties(test_ck_tile_fmha_mask_edge_tile PROPERTIES
    LABELS "${FMHA_MASK_COMMON_LABELS};${TEST_NAME};CK_TILE_FMHA_TESTS")
list(APPEND FMHA_QR_TDM_SCHED_TEST_TARGETS test_ck_tile_fmha_mask_edge_tile)

# The split-KV mask range arithmetic is a host test on every FMHA architecture.
add_gtest_executable(test_ck_tile_fmha_fwd_splitkv_mask test_fmha_fwd_splitkv_mask.cpp)
add_dependencies(${TEST_NAME} test_ck_tile_fmha_fwd_splitkv_mask)
get_test_property(test_ck_tile_fmha_fwd_splitkv_mask LABELS FMHA_SPLITKV_MASK_COMMON_LABELS)
set_tests_properties(test_ck_tile_fmha_fwd_splitkv_mask PROPERTIES
    LABELS "${FMHA_SPLITKV_MASK_COMMON_LABELS};${TEST_NAME};CK_TILE_FMHA_TESTS")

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
# Its tests that compile or run CMake scripts use this configuration's tools: named here,
# a tool that does not run fails the tests instead of skipping.
set(fmha_fwd_codegen_test_tools
    "CK_FMHA_TEST_HOST_CXX=${CMAKE_CXX_COMPILER}"
    "CK_FMHA_TEST_CMAKE=${CMAKE_COMMAND}"
    "CK_FMHA_TEST_HIP_CXX=${CMAKE_HIP_COMPILER}"
    "CK_FMHA_TEST_HIP_INCLUDE_DIR=${hip_INCLUDE_DIR}")
set_tests_properties(test_ck_tile_fmha_fwd_codegen PROPERTIES
    LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS;CK_TILE_FMHA_CODEGEN_TESTS"
    ENVIRONMENT "${fmha_fwd_codegen_test_tools}")

# Receipt-4 (PyTorch) deterministic fmha_bwd codegen: emitted instances, trimmed tiles
# and their dispatch. Pure Python, no GPU required.
set(FMHA_BWD_RECEIPT4_DET_PY_TEST test_ck_tile_fmha_bwd_receipt4_deterministic)
add_test(
    NAME ${FMHA_BWD_RECEIPT4_DET_PY_TEST}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_fmha_bwd_receipt4_deterministic.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(${FMHA_BWD_RECEIPT4_DET_PY_TEST}
    PROPERTIES LABELS "${TEST_NAME};CK_TILE_FMHA_TESTS")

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
