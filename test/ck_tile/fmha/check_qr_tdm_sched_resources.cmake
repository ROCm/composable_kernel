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
#              [-DEXPECTED_MIN_M128N256_ASM_KERNELS=<n>] [-DEXPECTED_MIN_M128N128_ASM_KERNELS=<n>]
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
if(NOT DEFINED EXPECTED_MIN_M128N256_ASM_KERNELS OR "${EXPECTED_MIN_M128N256_ASM_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_M128N256_ASM_KERNELS 0)
endif()
if(NOT DEFINED EXPECTED_MIN_M128N128_ASM_KERNELS OR "${EXPECTED_MIN_M128N128_ASM_KERNELS}" STREQUAL "")
    set(EXPECTED_MIN_M128N128_ASM_KERNELS 0)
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
set(num_m128n256_asm_kernels 0)
set(num_m128n128_asm_kernels 0)
set(failures "")
foreach(co ${code_objects})
    execute_process(COMMAND "${LLVM_READELF}" --notes "${co}"
                    RESULT_VARIABLE rc
                    OUTPUT_VARIABLE notes)
    if(NOT rc EQUAL 0)
        _fail_resource_check("llvm-readelf --notes failed (${rc}) on ${co}")
    endif()
    string(REPLACE "\n" ";" lines "${notes}")
    # Kernel metadata keys are sorted alphabetically, so .group_segment_fixed_size precedes .name
    # while .private_segment_fixed_size, .sgpr_spill_count, .vgpr_count, and .vgpr_spill_count
    # follow .name. Buffer .group_segment_fixed_size per kernel and validate once .name identifies
    # the kernel.
    set(name "")
    set(is_sched FALSE)
    set(is_m128n256_asm FALSE)
    set(is_m128n128_asm FALSE)
    set(vgpr_limit 1024)
    set(pending_lds -1)
    set(m128n256_asm_names "")
    set(m128n128_asm_names "")
    foreach(line ${lines})
        if(line MATCHES "^[ ]+\\.group_segment_fixed_size:[ ]+([0-9]+)")
            set(pending_lds "${CMAKE_MATCH_1}")
        elseif(line MATCHES "^[ ]+\\.name:[ ]+([^ ]+)")
            set(name "${CMAKE_MATCH_1}")
            set(is_sched FALSE)
            set(is_m128n256_asm FALSE)
            set(is_m128n128_asm FALSE)
            set(vgpr_limit 1024)
            if((name MATCHES "31BlockFmhaPipelineQRKSVSTdmSchedI" OR
                name MATCHES "29BlockFmhaPipelineQRKSVSTdmAsmI") AND
               NOT name MATCHES "GroupWgpL2KernelProbe")
                set(is_sched TRUE)
                math(EXPR num_kernels "${num_kernels} + 1")
                if(name MATCHES "6kentry(INS_8gfx125_tE|I)Li3EN")
                    set(vgpr_limit 336)
                    math(EXPR num_o3_kernels "${num_o3_kernels} + 1")
                elseif(name MATCHES "6kentry(INS_8gfx125_tE|I)Li2EN")
                    set(vgpr_limit 512)
                    if(name MATCHES "29BlockFmhaPipelineQRKSVSTdmAsmI" AND
                       name MATCHES "sequenceIJLi128ELi128ELi32ELi128ELi32ELi128EEE")
                        set(is_m128n128_asm TRUE)
                        if(NOT pending_lds EQUAL 145408)
                            list(APPEND failures
                                 ".group_segment_fixed_size = ${pending_lds} != 145408 in ${name}")
                        endif()
                        math(EXPR num_m128n128_asm_kernels "${num_m128n128_asm_kernels} + 1")
                        list(APPEND m128n128_asm_names "${name}")
                    endif()
                    math(EXPR num_o2_kernels "${num_o2_kernels} + 1")
                elseif(name MATCHES "6kentry(INS_8gfx125_tE|I)Li1EN")
                    # Co-resident 140 KiB D128 {128,64}x128 tiles launch at kBlockPerCu = 1 but
                    # pair two workgroups per CU (GroupWgpL2 / 2-WG residency), requiring <= 512
                    # VGPRs per wave on gfx125x (1,024 VGPRs/SIMD); 8-wave D128 256x128 also
                    # places 2 waves/SIMD within one workgroup (<= 512 VGPRs/wave).
                    if(name MATCHES "sequenceIJLi(256|128|64)ELi128ELi32ELi128ELi32ELi128EEE")
                        set(vgpr_limit 512)
                        math(EXPR num_d128_512_kernels "${num_d128_512_kernels} + 1")
                    elseif(name MATCHES "29BlockFmhaPipelineQRKSVSTdmAsmI" AND
                           name MATCHES "sequenceIJLi128ELi256ELi32ELi128ELi32ELi128EEE")
                        set(vgpr_limit 1024)
                        set(is_m128n256_asm TRUE)
                        if(NOT pending_lds EQUAL 323584)
                            list(APPEND failures
                                 ".group_segment_fixed_size = ${pending_lds} != 323584 in ${name}")
                        endif()
                        math(EXPR num_m128n256_asm_kernels "${num_m128n256_asm_kernels} + 1")
                        list(APPEND m128n256_asm_names "${name}")
                    else()
                        set(vgpr_limit 1024)
                    endif()
                    math(EXPR num_o1_kernels "${num_o1_kernels} + 1")
                else()
                    list(APPEND failures
                         "unrecognized kentry occupancy mangling in ${name}")
                endif()
            endif()
            set(pending_lds -1)
        elseif(is_sched AND
               line MATCHES "^[ ]+\\.(private_segment_fixed_size|vgpr_spill_count):[ ]+([0-9]+)")
            if(NOT CMAKE_MATCH_2 EQUAL 0)
                list(APPEND failures "${CMAKE_MATCH_1} = ${CMAKE_MATCH_2} in ${name}")
            endif()
        elseif((is_m128n256_asm OR is_m128n128_asm) AND
               line MATCHES "^[ ]+\\.(sgpr_spill_count):[ ]+([0-9]+)")
            if(NOT CMAKE_MATCH_2 EQUAL 0)
                list(APPEND failures "${CMAKE_MATCH_1} = ${CMAKE_MATCH_2} in ${name}")
            endif()
        elseif(is_sched AND line MATCHES "^[ ]+\\.vgpr_count:[ ]+([0-9]+)")
            if(CMAKE_MATCH_1 GREATER vgpr_limit)
                list(APPEND failures
                     ".vgpr_count = ${CMAKE_MATCH_1} > ${vgpr_limit} in ${name}")
            elseif(is_m128n256_asm AND CMAKE_MATCH_1 LESS 1009)
                list(APPEND failures
                     ".vgpr_count = ${CMAKE_MATCH_1} < 1009 (cold 1024-VGPR reservation failed; 16-VGPR granule requires >= 1009) in ${name}")
            elseif(is_m128n128_asm AND CMAKE_MATCH_1 LESS 508)
                list(APPEND failures
                     ".vgpr_count = ${CMAKE_MATCH_1} < 508 (cold 512-VGPR reservation failed) in ${name}")
            endif()
        endif()
    endforeach()

    # Build-time ISA safety gate for M128xN256 occ=1 hybrid inline-ASM kernels:
    # prove that (a) the inline-ASM entry/exit markers, TDM loads, dtype-matched WMMA/CVT ops,
    # and bi-directional -3 cluster barrier presence (required on hc4, forbidden on hc1) hold,
    # and (b) ZERO compiler-emitted instructions before ASM entry or between ASM exit and the
    # hot s_endpgm reference high VGPRs v256..v1023 or s_set_vgpr_msb (guaranteeing zero hidden
    # live-VGPR overlap with manual Banks 1..3).
    foreach(asm_kname ${m128n256_asm_names})
        execute_process(COMMAND "${LLVM_OBJDUMP}" -d --mcpu=gfx1250
                                "--disassemble-symbols=${asm_kname}" "${co}"
                        RESULT_VARIABLE rc
                        OUTPUT_VARIABLE disasm)
        if(NOT rc EQUAL 0)
            _fail_resource_check("llvm-objdump -d failed (${rc}) for ${asm_kname} in ${co}")
        endif()
        set(is_hc4 FALSE)
        if(asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li4EEE")
            set(is_hc4 TRUE)
        elseif(NOT asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li1EEE")
            list(APPEND failures "M128xN256 ASM unrecognized HeadCluster mangling in ${asm_kname}")
        endif()
        set(is_fp16 FALSE)
        if(asm_kname MATCHES "24BlockFmhaPipelineProblemI(DF16_DF16_DF16_|DhDhDh)")
            set(is_fp16 TRUE)
        elseif(NOT asm_kname MATCHES "24BlockFmhaPipelineProblemIDF16bDF16bDF16b")
            list(APPEND failures "M128xN256 ASM unrecognized dtype mangling in ${asm_kname}")
        endif()
        string(REPLACE "\n" ";" dlines "${disasm}")
        set(idx 0)
        set(asm_start_idx -1)
        set(asm_end_idx -1)
        set(endpgm_idx -1)
        set(has_tdm_load FALSE)
        set(has_tdm_store FALSE)
        set(has_lds_flush FALSE)
        set(saw_flush_pending FALSE)
        set(flush_wait_ready FALSE)
        set(has_ordered_lds_flush TRUE)
        set(has_csig FALSE)
        set(has_cwait FALSE)
        set(has_entry_wsm0 FALSE)
        set(has_exit_msb_reset FALSE)
        set(prev_dline "")
        set(has_wmma_bf16 FALSE)
        set(has_wmma_f16 FALSE)
        set(has_cvt_bf16 FALSE)
        set(has_cvt_f16 FALSE)
        foreach(dline ${dlines})
            if(endpgm_idx EQUAL -1)
                if(asm_start_idx EQUAL -1 AND dline MATCHES "s_mov_b32[ \t]+s74,[ \t]+0x76543210")
                    set(asm_start_idx ${idx})
                elseif(NOT asm_start_idx EQUAL -1 AND asm_end_idx EQUAL -1 AND
                       dline MATCHES "s_mov_b32[ \t]+s74,[ \t]+0x7654321f")
                    set(asm_end_idx ${idx})
                    if(prev_dline MATCHES "s_set_vgpr_msb[ \t]+(0x)?0([^0-9a-fA-F]|$)")
                        set(has_exit_msb_reset TRUE)
                    endif()
                endif()
                if(asm_start_idx EQUAL -1 AND
                   dline MATCHES "HW_REG_WAVE_SCHED_MODE[^)]*\\),[ \t]*([^ \t,;/]+)")
                    if(CMAKE_MATCH_1 MATCHES "^(0[xX])?0+$")
                        set(has_entry_wsm0 TRUE)
                    else()
                        set(has_entry_wsm0 FALSE)
                    endif()
                endif()
                if(NOT asm_start_idx EQUAL -1)
                    if(dline MATCHES "tensor_load_to_lds")
                        set(has_tdm_load TRUE)
                    endif()
                    if(dline MATCHES "ds_or_b32")
                        set(has_lds_flush TRUE)
                        set(saw_flush_pending TRUE)
                        set(flush_wait_ready FALSE)
                    endif()
                    if(saw_flush_pending AND dline MATCHES "s_wait_dscnt[ \t]+(0x0+|0)([^0-9a-fA-F]|$)")
                        set(flush_wait_ready TRUE)
                        set(saw_flush_pending FALSE)
                    endif()
                    if(dline MATCHES "tensor_store_from_lds")
                        set(has_tdm_store TRUE)
                        if(NOT flush_wait_ready)
                            set(has_ordered_lds_flush FALSE)
                        endif()
                    endif()
                    if(dline MATCHES "s_barrier_signal[ \t]+-3")
                        set(has_csig TRUE)
                    endif()
                    if(dline MATCHES "s_barrier_wait[ \t]+(-3|0xfffd)")
                        set(has_cwait TRUE)
                    endif()
                    if(dline MATCHES "v_wmma_f32_16x16x32_bf16")
                        set(has_wmma_bf16 TRUE)
                    endif()
                    if(dline MATCHES "v_wmma_f32_16x16x32_f16")
                        set(has_wmma_f16 TRUE)
                    endif()
                    if(dline MATCHES "v_cvt_pk_bf16_f32")
                        set(has_cvt_bf16 TRUE)
                    endif()
                    if(dline MATCHES "v_cvt_pk_f16_f32")
                        set(has_cvt_f16 TRUE)
                    endif()
                endif()
                if(NOT asm_start_idx EQUAL -1 AND
                   (dline MATCHES "[ \t]s_endpgm([ \t]|$)" OR
                    dline MATCHES "s_mov_b32[ \t]+s(74|82),[ \t]+0x7654322e"))
                    set(endpgm_idx ${idx})
                endif()
            endif()
            set(prev_dline "${dline}")
            math(EXPR idx "${idx} + 1")
        endforeach()
        if(asm_start_idx LESS 0 OR asm_end_idx LESS 0 OR endpgm_idx LESS 0)
            list(APPEND failures
                 "M128xN256 ASM markers missing (start=${asm_start_idx}, end=${asm_end_idx}, endpgm=${endpgm_idx}) in ${asm_kname}")
        else()
            if(NOT has_entry_wsm0 OR NOT has_tdm_load OR NOT has_tdm_store OR
               NOT has_lds_flush OR NOT has_ordered_lds_flush OR NOT has_exit_msb_reset)
                list(APPEND failures
                     "M128xN256 ASM missing entry-WSM0/TDM/ordered-lds_flush/exit-msb0 ops (wsm0=${has_entry_wsm0}, tdm_ld=${has_tdm_load}, tdm_st=${has_tdm_store}, flush=${has_lds_flush}, ordered_flush=${has_ordered_lds_flush}, exit_msb0=${has_exit_msb_reset}) in ${asm_kname}")
            endif()
            if(is_hc4 AND (NOT has_csig OR NOT has_cwait))
                list(APPEND failures
                     "M128xN256 hc4 ASM missing -3 cluster-sync ops (csig=${has_csig}, cwait=${has_cwait}) in ${asm_kname}")
            elseif((NOT is_hc4) AND (has_csig OR has_cwait))
                list(APPEND failures
                     "M128xN256 hc1 ASM emitted forbidden -3 cluster-sync ops (csig=${has_csig}, cwait=${has_cwait}) in ${asm_kname}")
            endif()
            if(is_fp16 AND (NOT has_wmma_f16 OR NOT has_cvt_f16 OR has_wmma_bf16 OR has_cvt_bf16))
                list(APPEND failures
                     "M128xN256 FP16 ASM dtype op mismatch (f16=${has_wmma_f16}/${has_cvt_f16}, bf16=${has_wmma_bf16}/${has_cvt_bf16}) in ${asm_kname}")
            elseif((NOT is_fp16) AND (NOT has_wmma_bf16 OR NOT has_cvt_bf16 OR has_wmma_f16 OR has_cvt_f16))
                list(APPEND failures
                     "M128xN256 BF16 ASM dtype op mismatch (bf16=${has_wmma_bf16}/${has_cvt_bf16}, f16=${has_wmma_f16}/${has_cvt_f16}) in ${asm_kname}")
            endif()
            # The two instructions immediately preceding s_mov_b32 s74, 0x76543210 are the ASM
            # block's own `s_set_vgpr_msb 0x0` and `s_mov_b32 s82, ...`.
            math(EXPR pre_limit "${asm_start_idx} - 2")
            set(pre_bad 0)
            set(post_bad 0)
            set(idx 0)
            foreach(dline ${dlines})
                if(idx LESS pre_limit)
                    if(dline MATCHES "s_set_vgpr_msb|v(25[6-9]|2[6-9][0-9]|[3-9][0-9][0-9]|10[0-2][0-9])([^0-9]|$)")
                        math(EXPR pre_bad "${pre_bad} + 1")
                    endif()
                elseif(idx GREATER asm_end_idx AND idx LESS endpgm_idx)
                    if(dline MATCHES "s_set_vgpr_msb|v(25[6-9]|2[6-9][0-9]|[3-9][0-9][0-9]|10[0-2][0-9])([^0-9]|$)")
                        math(EXPR post_bad "${post_bad} + 1")
                    endif()
                endif()
                math(EXPR idx "${idx} + 1")
            endforeach()
            if(pre_bad GREATER 0 OR post_bad GREATER 0)
                list(APPEND failures
                     "M128xN256 compiler leaked high VGPR (>=v256) or s_set_vgpr_msb outside ASM (pre=${pre_bad}, post=${post_bad}) in ${asm_kname}")
            endif()
        endif()
    endforeach()

    # Build-time ISA safety gate for M128xN128 occ=2 hybrid inline-ASM kernels:
    # prove that (a) entry WSM=0, inline-ASM entry/exit markers, TDM loads/stores, dtype-matched
    # WMMA/CVT ops, and bi-directional -3 cluster barrier presence (required on hc4, forbidden on
    # hc1) hold, and (b) ZERO compiler-emitted instructions before ASM entry or between ASM exit
    # and the hot s_endpgm reference high VGPRs v256..v1023 or s_set_vgpr_msb (guaranteeing zero
    # hidden live-VGPR overlap with manual Bank 1).
    foreach(asm_kname ${m128n128_asm_names})
        execute_process(COMMAND "${LLVM_OBJDUMP}" -d --mcpu=gfx1250
                                "--disassemble-symbols=${asm_kname}" "${co}"
                        RESULT_VARIABLE rc
                        OUTPUT_VARIABLE disasm)
        if(NOT rc EQUAL 0)
            _fail_resource_check("llvm-objdump -d failed (${rc}) for ${asm_kname} in ${co}")
        endif()
        set(is_hc4 FALSE)
        if(asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li4EEE")
            set(is_hc4 TRUE)
        elseif(NOT asm_kname MATCHES "35BlockFmhaPipelineQRKSVSTdmAsmPolicyI[^ ]+Li1EEE")
            list(APPEND failures "M128xN128 ASM unrecognized HeadCluster mangling in ${asm_kname}")
        endif()
        set(is_fp16 FALSE)
        if(asm_kname MATCHES "24BlockFmhaPipelineProblemI(DF16_DF16_DF16_|DhDhDh)")
            set(is_fp16 TRUE)
        elseif(NOT asm_kname MATCHES "24BlockFmhaPipelineProblemIDF16bDF16bDF16b")
            list(APPEND failures "M128xN128 ASM unrecognized dtype mangling in ${asm_kname}")
        endif()
        string(REPLACE "\n" ";" dlines "${disasm}")
        set(idx 0)
        set(asm_start_idx -1)
        set(asm_end_idx -1)
        set(endpgm_idx -1)
        set(has_tdm_load FALSE)
        set(has_tdm_store FALSE)
        set(has_lds_flush FALSE)
        set(saw_flush_pending FALSE)
        set(flush_wait_ready FALSE)
        set(has_ordered_lds_flush TRUE)
        set(has_csig FALSE)
        set(has_cwait FALSE)
        set(has_entry_wsm0 FALSE)
        set(has_exit_msb_reset FALSE)
        set(prev_dline "")
        set(has_wmma_bf16 FALSE)
        set(has_wmma_f16 FALSE)
        set(has_cvt_bf16 FALSE)
        set(has_cvt_f16 FALSE)
        foreach(dline ${dlines})
            if(endpgm_idx EQUAL -1)
                if(asm_start_idx EQUAL -1 AND dline MATCHES "s_mov_b32[ \t]+s82,[ \t]+0x76543210")
                    set(asm_start_idx ${idx})
                elseif(NOT asm_start_idx EQUAL -1 AND asm_end_idx EQUAL -1 AND
                       dline MATCHES "s_mov_b32[ \t]+s82,[ \t]+0x7654321f")
                    set(asm_end_idx ${idx})
                    if(prev_dline MATCHES "s_set_vgpr_msb[ \t]+(0x)?0([^0-9a-fA-F]|$)")
                        set(has_exit_msb_reset TRUE)
                    endif()
                endif()
                if(asm_start_idx EQUAL -1 AND
                   dline MATCHES "HW_REG_WAVE_SCHED_MODE[^)]*\\),[ \t]*([^ \t,;/]+)")
                    if(CMAKE_MATCH_1 MATCHES "^(0[xX])?0+$")
                        set(has_entry_wsm0 TRUE)
                    else()
                        set(has_entry_wsm0 FALSE)
                    endif()
                endif()
                if(NOT asm_start_idx EQUAL -1)
                    if(dline MATCHES "tensor_load_to_lds")
                        set(has_tdm_load TRUE)
                    endif()
                    if(dline MATCHES "ds_or_b32")
                        set(has_lds_flush TRUE)
                        set(saw_flush_pending TRUE)
                        set(flush_wait_ready FALSE)
                    endif()
                    if(saw_flush_pending AND dline MATCHES "s_wait_dscnt[ \t]+(0x0+|0)([^0-9a-fA-F]|$)")
                        set(flush_wait_ready TRUE)
                        set(saw_flush_pending FALSE)
                    endif()
                    if(dline MATCHES "tensor_store_from_lds")
                        set(has_tdm_store TRUE)
                        if(NOT flush_wait_ready)
                            set(has_ordered_lds_flush FALSE)
                        endif()
                    endif()
                    if(dline MATCHES "s_barrier_signal[ \t]+-3")
                        set(has_csig TRUE)
                    endif()
                    if(dline MATCHES "s_barrier_wait[ \t]+(-3|0xfffd)")
                        set(has_cwait TRUE)
                    endif()
                    if(dline MATCHES "v_wmma_f32_16x16x32_bf16")
                        set(has_wmma_bf16 TRUE)
                    endif()
                    if(dline MATCHES "v_wmma_f32_16x16x32_f16")
                        set(has_wmma_f16 TRUE)
                    endif()
                    if(dline MATCHES "v_cvt_pk_bf16_f32")
                        set(has_cvt_bf16 TRUE)
                    endif()
                    if(dline MATCHES "v_cvt_pk_f16_f32")
                        set(has_cvt_f16 TRUE)
                    endif()
                endif()
                if(NOT asm_start_idx EQUAL -1 AND
                   (dline MATCHES "[ \t]s_endpgm([ \t]|$)" OR
                    dline MATCHES "s_mov_b32[ \t]+s(74|82),[ \t]+0x7654322e"))
                    set(endpgm_idx ${idx})
                endif()
            endif()
            set(prev_dline "${dline}")
            math(EXPR idx "${idx} + 1")
        endforeach()
        if(asm_start_idx LESS 0 OR asm_end_idx LESS 0 OR endpgm_idx LESS 0)
            list(APPEND failures
                 "M128xN128 ASM markers missing (start=${asm_start_idx}, end=${asm_end_idx}, endpgm=${endpgm_idx}) in ${asm_kname}")
        else()
            if(NOT has_entry_wsm0 OR NOT has_tdm_load OR NOT has_tdm_store OR
               NOT has_lds_flush OR NOT has_ordered_lds_flush OR NOT has_exit_msb_reset)
                list(APPEND failures
                     "M128xN128 ASM missing entry-WSM0/TDM/ordered-lds_flush/exit-msb0 ops (wsm0=${has_entry_wsm0}, tdm_ld=${has_tdm_load}, tdm_st=${has_tdm_store}, flush=${has_lds_flush}, ordered_flush=${has_ordered_lds_flush}, exit_msb0=${has_exit_msb_reset}) in ${asm_kname}")
            endif()
            if(is_hc4 AND (NOT has_csig OR NOT has_cwait))
                list(APPEND failures
                     "M128xN128 hc4 ASM missing -3 cluster-sync ops (csig=${has_csig}, cwait=${has_cwait}) in ${asm_kname}")
            elseif((NOT is_hc4) AND (has_csig OR has_cwait))
                list(APPEND failures
                     "M128xN128 hc1 ASM emitted forbidden -3 cluster-sync ops (csig=${has_csig}, cwait=${has_cwait}) in ${asm_kname}")
            endif()
            if(is_fp16 AND (NOT has_wmma_f16 OR NOT has_cvt_f16 OR has_wmma_bf16 OR has_cvt_bf16))
                list(APPEND failures
                     "M128xN128 FP16 ASM dtype op mismatch (f16=${has_wmma_f16}/${has_cvt_f16}, bf16=${has_wmma_bf16}/${has_cvt_bf16}) in ${asm_kname}")
            elseif((NOT is_fp16) AND (NOT has_wmma_bf16 OR NOT has_cvt_bf16 OR has_wmma_f16 OR has_cvt_f16))
                list(APPEND failures
                     "M128xN128 BF16 ASM dtype op mismatch (bf16=${has_wmma_bf16}/${has_cvt_bf16}, f16=${has_wmma_f16}/${has_cvt_f16}) in ${asm_kname}")
            endif()
            # The two instructions immediately preceding s_mov_b32 s82, 0x76543210 are the ASM
            # block's own `s_set_vgpr_msb 0x0` and `s_mov_b32 s72, ...`.
            math(EXPR pre_limit "${asm_start_idx} - 2")
            set(pre_bad 0)
            set(post_bad 0)
            set(idx 0)
            foreach(dline ${dlines})
                if(idx LESS pre_limit)
                    if(dline MATCHES "s_set_vgpr_msb|v(25[6-9]|2[6-9][0-9]|[3-9][0-9][0-9]|10[0-2][0-9])([^0-9]|$)")
                        math(EXPR pre_bad "${pre_bad} + 1")
                    endif()
                elseif(idx GREATER asm_end_idx AND idx LESS endpgm_idx)
                    if(dline MATCHES "s_set_vgpr_msb|v(25[6-9]|2[6-9][0-9]|[3-9][0-9][0-9]|10[0-2][0-9])([^0-9]|$)")
                        math(EXPR post_bad "${post_bad} + 1")
                    endif()
                endif()
                math(EXPR idx "${idx} + 1")
            endforeach()
            if(pre_bad GREATER 0 OR post_bad GREATER 0)
                list(APPEND failures
                     "M128xN128 compiler leaked high VGPR (>=v256) or s_set_vgpr_msb outside ASM (pre=${pre_bad}, post=${post_bad}) in ${asm_kname}")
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
if(num_m128n256_asm_kernels LESS EXPECTED_MIN_M128N256_ASM_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_M128N256_ASM_KERNELS} D128 M128xN256 occ=1 ASM "
        "BlockFmhaPipelineQRKSVSTdmAsm kernels in ${TEST_BINARY}, found ${num_m128n256_asm_kernels}")
endif()
if(num_m128n128_asm_kernels LESS EXPECTED_MIN_M128N128_ASM_KERNELS)
    _fail_resource_check(
        "expected at least ${EXPECTED_MIN_M128N128_ASM_KERNELS} D128 M128xN128 occ=2 ASM "
        "BlockFmhaPipelineQRKSVSTdmAsm kernels in ${TEST_BINARY}, found ${num_m128n128_asm_kernels}")
endif()
if(failures)
    string(REPLACE ";" "\n" failures "${failures}")
    _fail_resource_check("qr_tdm_sched kernels violate resource/spill budget:\n${failures}")
endif()
message(STATUS
    "qr_tdm_sched resources (${bin_name}): ${num_kernels} kernels "
    "(o1=${num_o1_kernels} [d128_512=${num_d128_512_kernels}, m128n256_asm=${num_m128n256_asm_kernels}], "
    "o2=${num_o2_kernels} [m128n128_asm=${num_m128n128_asm_kernels}], "
    "o3=${num_o3_kernels}), "
    "no scratch, no VGPR spills, within occupancy VGPR limits")
