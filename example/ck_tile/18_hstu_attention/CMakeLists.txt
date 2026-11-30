# Compile options common to the libraries and the example executables.
set(HSTU_ATTENTION_COMMON_COMPILE_OPTIONS -Wno-undefined-func-template -Wno-float-equal -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=3)

# Arch-selection macro: needed by both the libraries and the example executables, since
# host-side helpers in the headers (eg. get_peak_flops_per_second()) are compiled into the
# examples and select their behavior via the __hstu_gfx*__ macros.
if(GPU_TARGETS MATCHES "gfx125")
    set(HSTU_ATTENTION_ARCH_DEFINE -DBUILD_HSTU_FOR_GFX125)
elseif(GPU_TARGETS MATCHES "gfx95")
    set(HSTU_ATTENTION_ARCH_DEFINE -DBUILD_HSTU_FOR_GFX95)
else()
    set(HSTU_ATTENTION_ARCH_DEFINE -DBUILD_HSTU_FOR_GFX94)
endif()

# The example executables only need the common options and the arch macro.
set(EXAMPLE_HSTU_ATTENTION_COMPILE_OPTIONS ${HSTU_ATTENTION_COMMON_COMPILE_OPTIONS} ${HSTU_ATTENTION_ARCH_DEFINE})

# The fwd/bwd libraries also need the arch-specific code-gen options.
set(HSTU_ATTENTION_FWD_LIB_COMPILE_OPTIONS ${HSTU_ATTENTION_COMMON_COMPILE_OPTIONS} ${HSTU_ATTENTION_ARCH_DEFINE})
set(HSTU_ATTENTION_BWD_LIB_COMPILE_OPTIONS ${HSTU_ATTENTION_COMMON_COMPILE_OPTIONS} ${HSTU_ATTENTION_ARCH_DEFINE})

if(GPU_TARGETS MATCHES "gfx125")
    list(APPEND HSTU_ATTENTION_FWD_LIB_COMPILE_OPTIONS -fno-slp-vectorize)
elseif(GPU_TARGETS MATCHES "gfx95")
    ## disable slp-vectorize improve pipelines performance on gfx950
    list(APPEND HSTU_ATTENTION_FWD_LIB_COMPILE_OPTIONS -fno-slp-vectorize)
    list(APPEND HSTU_ATTENTION_BWD_LIB_COMPILE_OPTIONS -fno-slp-vectorize)
endif()

# Source lists for the forward path
file(GLOB FWD_INSTANCE_SRCS instances/*_forward_*.cpp)
set(FWD_INTERFACE_SRCS  hstu_attention_no_group_forward_bf16.cpp  hstu_attention_no_group_forward_fp16.cpp hstu_attention_group_forward_bf16.cpp hstu_attention_group_forward_fp16.cpp)

# Source lists for the backward path
file(GLOB BWD_INSTANCE_SRCS instances/*_backward_*.cpp)
set(BWD_INTERFACE_SRCS  hstu_attention_no_group_backward_bf16.cpp  hstu_attention_no_group_backward_fp16.cpp hstu_attention_group_backward_bf16.cpp hstu_attention_group_backward_fp16.cpp)

file(GLOB OTHER_INTERFACE_SRCS "hstu_generate_*_random_number_*.cpp")

# Forward library: libhstufwd.so
add_library(hstufwd SHARED EXCLUDE_FROM_ALL ${FWD_INTERFACE_SRCS} ${FWD_INSTANCE_SRCS})
target_include_directories(hstufwd PUBLIC ${CMAKE_CURRENT_LIST_DIR})
target_compile_options(hstufwd PRIVATE ${HSTU_ATTENTION_FWD_LIB_COMPILE_OPTIONS})

# Backward library: libhstubwd.so
add_library(hstubwd SHARED EXCLUDE_FROM_ALL ${BWD_INTERFACE_SRCS} ${BWD_INSTANCE_SRCS})
target_include_directories(hstubwd PUBLIC ${CMAKE_CURRENT_LIST_DIR})
target_compile_options(hstubwd PRIVATE ${HSTU_ATTENTION_BWD_LIB_COMPILE_OPTIONS})

set(EXAMPLE_HSTU_ATTENTION_FWD "tile_example_hstu_attention_fwd")
# not using add_example_executable() to add this target, since we don't want this to have
# to be included in "make all/install/check"
message("adding example ${EXAMPLE_HSTU_ATTENTION_FWD}")
add_executable(${EXAMPLE_HSTU_ATTENTION_FWD} EXCLUDE_FROM_ALL example_hstu_attention_fwd.cpp)
target_include_directories(${EXAMPLE_HSTU_ATTENTION_FWD} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_sources(${EXAMPLE_HSTU_ATTENTION_FWD} PRIVATE ${OTHER_INTERFACE_SRCS})
target_compile_options(${EXAMPLE_HSTU_ATTENTION_FWD} PRIVATE ${EXAMPLE_HSTU_ATTENTION_COMPILE_OPTIONS})
target_link_libraries(${EXAMPLE_HSTU_ATTENTION_FWD} PRIVATE hstufwd)

set(EXAMPLE_HSTU_ATTENTION_BWD "tile_example_hstu_attention_bwd")
# not using add_example_executable() to add this target, since we don't want this to have
# to be included in "make all/install/check"
message("adding example ${EXAMPLE_HSTU_ATTENTION_BWD}")
add_executable(${EXAMPLE_HSTU_ATTENTION_BWD} EXCLUDE_FROM_ALL example_hstu_attention_bwd.cpp)
target_include_directories(${EXAMPLE_HSTU_ATTENTION_BWD} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_sources(${EXAMPLE_HSTU_ATTENTION_BWD} PRIVATE ${OTHER_INTERFACE_SRCS})
target_compile_options(${EXAMPLE_HSTU_ATTENTION_BWD} PRIVATE ${EXAMPLE_HSTU_ATTENTION_COMPILE_OPTIONS})
target_link_libraries(${EXAMPLE_HSTU_ATTENTION_BWD} PRIVATE hstufwd hstubwd)

# TODO: we have to turn off this global prop, otherwise the progress bar generated
# by cmake will print too many files, execvp: /bin/sh: Argument list too long
# however, this property may affect global
# TODO: consider codegen a makefile by us
set_property(GLOBAL PROPERTY RULE_MESSAGES OFF)
