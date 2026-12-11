# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

add_gtest_executable(unit_sequence unit_sequence.cpp)
if(result EQUAL 0)
  target_link_libraries(unit_sequence PRIVATE utility)
endif()

add_gtest_executable(unit_ford unit_ford.cpp)
if(result EQUAL 0)
  target_link_libraries(unit_ford PRIVATE utility)
endif()

add_gtest_executable(unit_sequence_helper unit_sequence_helper.cpp)
if(result EQUAL 0)
  target_link_libraries(unit_sequence_helper PRIVATE utility)
endif()

add_gtest_executable(unit_tensor_descriptor_functors unit_tensor_descriptor_functors.cpp)
if(result EQUAL 0)
  target_link_libraries(unit_tensor_descriptor_functors PRIVATE utility)
endif()

add_gtest_executable(unit_conv_custom_transforms unit_conv_custom_transforms.cpp)
if(result EQUAL 0)
  target_link_libraries(unit_conv_custom_transforms PRIVATE utility)
endif()

add_gtest_executable(unit_index_expression unit_index_expression.cpp)
if(result EQUAL 0)
  target_link_libraries(unit_index_expression PRIVATE utility)
endif()

add_gtest_executable(unit_tensor_descriptor_element_space_size
                     unit_tensor_descriptor_element_space_size.cpp)
if(result EQUAL 0)
  target_link_libraries(unit_tensor_descriptor_element_space_size PRIVATE utility)
endif()