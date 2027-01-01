# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# the kernels are those of the example
if(TARGET tile_mla_decode_instances)
  add_gtest_executable(test_ck_tile_mla_decode_host test_mla_decode_host.cpp)
  target_link_libraries(test_ck_tile_mla_decode_host PRIVATE tile_mla_decode_instances)
  ck_tile_restrict_archs(test_ck_tile_mla_decode_host "^gfx125")

  add_gtest_executable(test_ck_tile_mla_decode test_mla_decode.cpp)
  target_link_libraries(test_ck_tile_mla_decode PRIVATE tile_mla_decode_instances)
  ck_tile_restrict_archs(test_ck_tile_mla_decode "^gfx125")

  add_gtest_executable(test_ck_tile_mla_decode_fp8 test_mla_decode_fp8.cpp)
  target_link_libraries(test_ck_tile_mla_decode_fp8 PRIVATE tile_mla_decode_instances)
  ck_tile_restrict_archs(test_ck_tile_mla_decode_fp8 "^gfx125")

  # Every instance in few and small launches: the regression tests do not run in CI on gfx1250.
  add_gtest_executable(test_ck_tile_mla_decode_smoke test_mla_decode_smoke.cpp)
  target_link_libraries(test_ck_tile_mla_decode_smoke PRIVATE tile_mla_decode_instances)
  ck_tile_restrict_archs(test_ck_tile_mla_decode_smoke "^gfx125")

  # The kernels once more, with their assembly kept: a wait that the expert scheduling mode needs
  # and the compiler leaves out makes the results wrong too seldom for the tests above to rely on.
  get_target_property(MLA_KERNEL_SOURCE_DIR tile_mla_decode_instances SOURCE_DIR)
  get_target_property(MLA_KERNEL_SOURCES tile_mla_decode_instances SOURCES)
  list(TRANSFORM MLA_KERNEL_SOURCES PREPEND ${MLA_KERNEL_SOURCE_DIR}/)
  add_library(tile_mla_decode_assembly OBJECT ${MLA_KERNEL_SOURCES})
  set_source_files_properties(${MLA_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
  target_include_directories(tile_mla_decode_assembly PRIVATE ${MLA_KERNEL_SOURCE_DIR})
  get_target_property(MLA_KERNEL_ARCHS tile_mla_decode_instances HIP_ARCHITECTURES)
  get_target_property(MLA_KERNEL_OPTIONS tile_mla_decode_instances COMPILE_OPTIONS)
  set_target_properties(tile_mla_decode_assembly PROPERTIES
    HIP_ARCHITECTURES "${MLA_KERNEL_ARCHS}"
    COMPILE_OPTIONS "${MLA_KERNEL_OPTIONS};-save-temps=obj")
  # preprocessed on its own, the source shows casts that macros of the HIP headers make
  target_compile_options(tile_mla_decode_assembly PRIVATE -Wno-old-style-cast)

  foreach(all_tests tests check smoke)
    add_dependencies(${all_tests} tile_mla_decode_assembly)
  endforeach()

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  # Clang 24 spills a few registers of the tallest bf16 tiles, which costs little.
  set(MLA_NO_SPILLS "")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 24)
    set(MLA_NO_SPILLS --no-spills)
  endif()
  add_test(NAME test_ck_tile_mla_expert_mode_waits
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/check_expert_mode_waits.py
                   --min-kernels 16 ${MLA_NO_SPILLS}
                   ${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/tile_mla_decode_assembly.dir)
  add_test(NAME test_ck_tile_mla_expert_mode_waits_checker
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/test_check_expert_mode_waits.py)
  set_tests_properties(test_ck_tile_mla_expert_mode_waits test_ck_tile_mla_expert_mode_waits_checker
    PROPERTIES LABELS "SMOKE_TEST")

  add_custom_target(ck_tile_mla_tests DEPENDS
    test_ck_tile_mla_decode_host
    test_ck_tile_mla_decode
    test_ck_tile_mla_decode_fp8
    test_ck_tile_mla_decode_smoke
    tile_mla_decode_assembly)
endif()
