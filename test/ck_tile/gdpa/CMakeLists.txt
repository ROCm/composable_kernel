# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_NAME "test_ck_tile_gdpa")

# The GDPA code generator: instance inventory, dispatch constraints and the dispatcher compiled
# for the host against stub instances. Pure Python, no GPU required.
add_test(
    NAME test_ck_tile_gdpa_fwd_codegen
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_gdpa_fwd_codegen.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(test_ck_tile_gdpa_fwd_codegen PROPERTIES
    LABELS "${TEST_NAME};CK_TILE_GDPA_TESTS")

# Umbrella target of the GDPA tests: ninja test_ck_tile_gdpa (CI forces it when 58_gdpa changes)
add_custom_target(${TEST_NAME})

# gdpa_fwd against the CPU reference, on gfx125x (the only targets with GDPA instances)
if(GPU_TARGETS MATCHES "gfx125" AND TARGET tile_gdpa_fwd_instances)
    add_gtest_executable(test_ck_tile_gdpa_fwd test_gdpa_fwd.cpp)
    target_link_libraries(test_ck_tile_gdpa_fwd PRIVATE tile_gdpa_fwd_instances)
    get_test_property(test_ck_tile_gdpa_fwd LABELS GDPA_COMMON_LABELS)
    set_tests_properties(test_ck_tile_gdpa_fwd PROPERTIES
        LABELS "${GDPA_COMMON_LABELS};${TEST_NAME};CK_TILE_GDPA_TESTS"
        TIMEOUT 3600)
    add_dependencies(${TEST_NAME} test_ck_tile_gdpa_fwd)
endif()

# Umbrella target to build and run all ck_tile gdpa tests
# Usage: ninja ck_tile_gdpa_tests
add_custom_target(ck_tile_gdpa_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -C ${CMAKE_CFG_INTDIR} -L "CK_TILE_GDPA_TESTS"
    DEPENDS ${TEST_NAME}
    USES_TERMINAL
    COMMENT "Running all ck_tile gdpa tests..."
)
