# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MX_GEMM_COMPILE_OPTIONS -Wno-undefined-func-template)
if(CK_USE_OCP_FP8)
    list(APPEND TEST_MX_GEMM_COMPILE_OPTIONS -DCK_TILE_USE_OCP_FP8)
endif()

if(GPU_TARGETS MATCHES "gfx95")
    add_gtest_executable(test_ck_tile_mx_gemm_async_rcr test_mx_gemm_async_rcr.cpp)
    target_compile_options(test_ck_tile_mx_gemm_async_rcr PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    add_gtest_executable(test_ck_tile_mx_gemm_async_rrr test_mx_gemm_async_rrr.cpp)
    target_compile_options(test_ck_tile_mx_gemm_async_rrr PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    add_gtest_executable(test_ck_tile_mx_gemm_async_crr test_mx_gemm_async_crr.cpp)
    target_compile_options(test_ck_tile_mx_gemm_async_crr PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    add_gtest_executable(test_ck_tile_mx_gemm_async_ccr test_mx_gemm_async_ccr.cpp)
    target_compile_options(test_ck_tile_mx_gemm_async_ccr PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    add_gtest_executable(test_ck_tile_mx_gemm_async_rcr_large_cases test_mx_gemm_async_rcr_large_cases.cpp)
    target_compile_options(test_ck_tile_mx_gemm_async_rcr_large_cases PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
else()
    message(DEBUG "Skipping ck_tile MX GEMM tests for current target")
endif()

if(GPU_TARGETS MATCHES "gfx125")
    add_gtest_executable(test_ck_tile_mx_gemm_splitk_support test_mx_gemm_splitk_support.cpp)
    target_compile_options(test_ck_tile_mx_gemm_splitk_support PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    add_gtest_executable(test_ck_tile_mx_gemm_e8m0_gfx1250 test_mx_gemm_e8m0_gfx1250.cpp)
    target_compile_options(test_ck_tile_mx_gemm_e8m0_gfx1250 PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    add_gtest_executable(test_ck_tile_mx_gemm_pipeline_tdm_wmma test_mx_gemm_pipeline_comp_tdm_wmma.cpp)
    target_compile_options(test_ck_tile_mx_gemm_pipeline_tdm_wmma PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    # The TDM rows above with shapes sized for the gfx1250 emulator smoke stage
    # (test_mx_gemm_pipeline_smoke_cases.inc).
    add_gtest_executable(test_ck_tile_mx_gemm_pipeline_tdm_wmma_smoke test_mx_gemm_pipeline_comp_tdm_wmma_smoke.cpp)
    # bf16 C on TDM V1/V2 for FP8 and FP4, sized for the gfx1250 emulator smoke stage.
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_bf16c test_mx_gemm_tdm_bf16c.cpp)
    # Host-only: the TDM MX argument gates of MxGemmKernel::IsSupportedArgument and the LDS sizing
    # of the TDM policies, pipelines and kernels.
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_gates test_mx_gemm_tdm_gates.cpp)
    # FP6 on TDM V1/V2 with fp16 and bf16 C, sized for the smoke stage.
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_fp6 test_mx_gemm_tdm_fp6.cpp)
    # FP6 with bf16 C on TDM V1/V2 over K loops of 1 to 48 tiles.
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_fp6_kloop_shapes test_mx_gemm_tdm_fp6_kloop_shapes.cpp)
    # K tails on TDM V1/V2 for FP8, FP4 and FP6: K not a multiple of the K tile, of 128 or of the
    # 32-element scale block, sized for the smoke stage.
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_k_tail test_mx_gemm_tdm_k_tail.cpp)
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_v3 test_mx_gemm_tdm_v3.cpp)
    # comp_tdm_v3 with the read-ahead K loop and the scales in LDS (swizzled scale layout).
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_v3_readahead test_mx_gemm_tdm_v3_readahead.cpp)
    # Its deep-K and full K-tail cases (REGRESSION_TESTS: over a minute on the emulator).
    add_gtest_executable(test_ck_tile_mx_gemm_tdm_v3_readahead_large_cases
                         test_mx_gemm_tdm_v3_readahead_large_cases.cpp)
    # TDM exists only on gfx125. add_gtest_executable drops a source whose name carries a type
    # missing from DTYPES ("_bf16" for the bf16c test), or carries "mx_" (or "wmma") while
    # SUPPORTED_GPU_TARGETS, the requested targets the compiler supports, has no gfx95/gfx125
    # (or gfx11/gfx12) target, so the targets may not exist. The FP6 and K-tail sources carry no
    # type token on purpose: ck_tile ignores CK_ENABLE_*, so their fp16 and bf16 C rows build under
    # any DTYPES.
    foreach(test_target test_ck_tile_mx_gemm_pipeline_tdm_wmma_smoke test_ck_tile_mx_gemm_tdm_bf16c
                        test_ck_tile_mx_gemm_tdm_gates test_ck_tile_mx_gemm_tdm_fp6
                        test_ck_tile_mx_gemm_tdm_fp6_kloop_shapes test_ck_tile_mx_gemm_tdm_k_tail
                        test_ck_tile_mx_gemm_tdm_v3 test_ck_tile_mx_gemm_tdm_v3_readahead
                        test_ck_tile_mx_gemm_tdm_v3_readahead_large_cases)
        if(TARGET ${test_target})
            target_compile_options(${test_target} PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
            ck_tile_restrict_archs(${test_target} "^gfx125")
        endif()
    endforeach()
    # Fails if a compiler change makes the read-ahead kernels use scratch (the read-ahead loop
    # runs close to the VGPR budget; other read orders spill at this tile).
    if(TARGET test_ck_tile_mx_gemm_tdm_v3_readahead)
        get_filename_component(_llvm_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        find_program(CK_LLVM_OBJDUMP llvm-objdump HINTS "${_llvm_bin_dir}" NO_DEFAULT_PATH)
        find_program(CK_LLVM_READELF llvm-readelf HINTS "${_llvm_bin_dir}" NO_DEFAULT_PATH)
        if(CK_LLVM_OBJDUMP AND CK_LLVM_READELF)
            add_test(NAME test_ck_tile_mx_gemm_tdm_v3_readahead_resources
                COMMAND ${CMAKE_COMMAND}
                    -DTEST_BINARY=$<TARGET_FILE:test_ck_tile_mx_gemm_tdm_v3_readahead>
                    -DLLVM_OBJDUMP=${CK_LLVM_OBJDUMP}
                    -DLLVM_READELF=${CK_LLVM_READELF}
                    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/mx_tdm_v3_readahead_resources
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/../gemm/check_comp_tdm_v3_resources.cmake)
            set_tests_properties(test_ck_tile_mx_gemm_tdm_v3_readahead_resources
                PROPERTIES LABELS "SMOKE_TEST")
        endif()
    endif()
    add_subdirectory(tdm_scheduled)
    add_subdirectory(tdm_ring)
endif()

if(GPU_TARGETS MATCHES "gfx95|gfx125")
    # Host-only: the MX test helpers (6-bit fillers, E8M0 scales, tolerance). They serve the MX GEMM
    # tests of both gfx95 and gfx125, so they are built for either.
    add_gtest_executable(test_ck_tile_mx_gemm_host_helpers test_mx_gemm_host_helpers.cpp)
    if(TARGET test_ck_tile_mx_gemm_host_helpers)
        target_compile_options(test_ck_tile_mx_gemm_host_helpers PRIVATE ${TEST_MX_GEMM_COMPILE_OPTIONS})
    endif()
endif()
