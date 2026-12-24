// SPDX-License-Identifier: MIT
// Copyright (c) 2018-2025, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#define BOOL_SWITCH(COND1, CONST_NAME1, ...)    \
    [&] {                                       \
        if(COND1)                               \
        {                                       \
            constexpr bool CONST_NAME1 = true;  \
            __VA_ARGS__();                      \
        }                                       \
        else                                    \
        {                                       \
            constexpr bool CONST_NAME1 = false; \
            __VA_ARGS__();                      \
        }                                       \
    }()

#define BOOL_SWITCH_2(COND1, CONST_NAME1, COND2, CONST_NAME2, ...) \
    [&] {                                                          \
        if(COND1)                                                  \
        {                                                          \
            constexpr bool CONST_NAME1 = true;                     \
            BOOL_SWITCH(COND2, CONST_NAME2, ##__VA_ARGS__);        \
        }                                                          \
        else                                                       \
        {                                                          \
            constexpr bool CONST_NAME1 = false;                    \
            BOOL_SWITCH(COND2, CONST_NAME2, ##__VA_ARGS__);        \
        }                                                          \
    }()

#define BOOL_SWITCH_3(COND1, CONST_NAME1, COND2, CONST_NAME2, COND3, CONST_NAME3, ...) \
    [&] {                                                                              \
        if(COND1)                                                                      \
        {                                                                              \
            constexpr bool CONST_NAME1 = true;                                         \
            BOOL_SWITCH_2(COND2, CONST_NAME2, COND3, CONST_NAME3, ##__VA_ARGS__);      \
        }                                                                              \
        else                                                                           \
        {                                                                              \
            constexpr bool CONST_NAME1 = false;                                        \
            BOOL_SWITCH_2(COND2, CONST_NAME2, COND3, CONST_NAME3, ##__VA_ARGS__);      \
        }                                                                              \
    }()

// Same as BOOL_SWITCH(), except that when FIXED_TRUE (a constant expression) is true, COND1 is
// ignored and only the CONST_NAME1 == true branch is instantiated
#define BOOL_SWITCH_UNLESS_FIXED_TRUE(FIXED_TRUE, COND1, CONST_NAME1, ...) \
    [&] {                                                                  \
        if constexpr(FIXED_TRUE)                                           \
        {                                                                  \
            constexpr bool CONST_NAME1 = true;                             \
            __VA_ARGS__();                                                 \
        }                                                                  \
        else                                                               \
        {                                                                  \
            BOOL_SWITCH(COND1, CONST_NAME1, ##__VA_ARGS__);                \
        }                                                                  \
    }()
