# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# comp_tdm_ring (the gfx1250 FP6 ring MX GEMM pipeline). Included from ../CMakeLists.txt under its
# gfx125 block, so TEST_MX_GEMM_COMPILE_OPTIONS is set.
# Host-only: the rules, the LDS layout and the walk.
add_gtest_executable(test_ck_tile_mx_gemm_tdm_ring_host test_mx_gemm_tdm_ring_host.cpp)
# The host test includes parity_cases.inc: the rows of parity_cases.py, which the dispatcher's
# test_mx_gemm_tdm_ring.py also checks against tile_engine's mx_tdm_ring.py.
if(TARGET test_ck_tile_mx_gemm_tdm_ring_host)
    set(MX_TDM_RING_PARITY_INC ${CMAKE_CURRENT_BINARY_DIR}/parity_cases.inc)
    add_custom_command(
        OUTPUT ${MX_TDM_RING_PARITY_INC}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/parity_cases.py
                --output ${MX_TDM_RING_PARITY_INC}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/parity_cases.py
                ${PROJECT_SOURCE_DIR}/tile_engine/ops/gemm/mx_gemm/mx_tdm_ring.py
                ${PROJECT_SOURCE_DIR}/tile_engine/ops/gemm/mx_gemm/mx_tdm_common.py
        COMMENT "Generating comp_tdm_ring parity_cases.inc")
    target_sources(test_ck_tile_mx_gemm_tdm_ring_host PRIVATE ${MX_TDM_RING_PARITY_INC})
    target_include_directories(test_ck_tile_mx_gemm_tdm_ring_host
                               PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
endif()
# On a gfx1250 device, bitwise against the reference on the sparse check inputs: a few problems of
# several tiles and periods in the smoke test, the rest a regression test (test/CMakeLists.txt).
add_gtest_executable(test_ck_tile_mx_gemm_tdm_ring_smoke test_mx_gemm_tdm_ring_smoke.cpp)
add_gtest_executable(test_ck_tile_mx_gemm_tdm_ring test_mx_gemm_tdm_ring.cpp)
# Every regression case compiled for gfx1250 and checked as a problem its instance runs, without a
# launch.
add_gtest_executable(test_ck_tile_mx_gemm_tdm_ring_cases test_mx_gemm_tdm_ring.cpp)
# Operands past 2^31 bytes, checked on sampled rows (a regression test too).
add_gtest_executable(test_ck_tile_mx_gemm_tdm_ring_large_cases test_mx_gemm_tdm_ring_large_cases.cpp)
# The scheduling options of example 56, which builds the ring's instances too: expert scheduling
# mode, no post-RA machine scheduler, and register class priority over globalness in the greedy
# allocator.
set(MX_TDM_RING_SCHED_OPTIONS "SHELL:-mllvm -amdgpu-expert-scheduling-mode"
                              "SHELL:-mllvm -enable-post-misched=false"
                              "SHELL:-mllvm -greedy-regclass-priority-trumps-globalness")
foreach(test_target test_ck_tile_mx_gemm_tdm_ring_host test_ck_tile_mx_gemm_tdm_ring_smoke
                    test_ck_tile_mx_gemm_tdm_ring test_ck_tile_mx_gemm_tdm_ring_cases
                    test_ck_tile_mx_gemm_tdm_ring_large_cases)
    if(TARGET ${test_target})
        target_compile_options(${test_target} PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS}
                                                      ${MX_TDM_RING_SCHED_OPTIONS})
        # The ring tests share comp_tdm_scheduled's test helpers (tdm_scheduled/...).
        target_include_directories(${test_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
        ck_tile_restrict_archs(${test_target} "^gfx125")
    endif()
endforeach()
if(TARGET test_ck_tile_mx_gemm_tdm_ring_cases)
    target_compile_definitions(test_ck_tile_mx_gemm_tdm_ring_cases PRIVATE MX_TDM_SCHEDULED_DRY_RUN)
endif()
