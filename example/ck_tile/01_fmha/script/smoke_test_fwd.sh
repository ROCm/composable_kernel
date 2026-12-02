#!/bin/bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# TODO: run this script from CK root or build directory
set -euo pipefail

SCRIPT_DIR=$(cd $(dirname "${BASH_SOURCE[0]}") && pwd)
EXE_NAME=tile_example_fmha_fwd
EXE="$(find . -name $EXE_NAME -type f | head -n 1)"
KNAME=1
GPU_arch=$GPU_arch
if [ -z "$GPU_arch" ] ; then
    GPU_arch=$(rocminfo | grep -E 'Name:\s+gfx' | head -n1 | awk '{print $2}')
fi

export CK_WARMUP=0
export CK_REPEAT=1

CURR_FAILS_FILE=${CURR_FAILS_FILE:-"fmha_fwd_fails_$GPU_arch.txt"}
rm -f $CURR_FAILS_FILE
touch $CURR_FAILS_FILE
KNOWN_FAILS_FILE=${KNOWN_FAILS_FILE:-"$SCRIPT_DIR/fmha_fwd_known_fails_$GPU_arch.txt"}

COMMON_ARGS='-v=1 -warmup=0 -repeat=1'
# mode=0
# export HIP_VISIBLE_DEVICES=4

TEST_SPLITKV=0
TEST_APPENDKV=0
TEST_STREAM_SINK=0
TEST_GPTOSS_SINK=0
# options:
#    -s: run splitkv tests
#    -a: run appendkv tests
#    -m: run StreamLLM sink mask tests (requires sink=true kernels)
#    -g: run GPT-OSS sink init tests (requires sink=true kernels)
while getopts ":samg" opt; do
    case "${opt}" in
        s)
            TEST_SPLITKV=1
            ;;
        a)
            TEST_APPENDKV=1
            ;;
        m)
            TEST_STREAM_SINK=1
            ;;
        g)
            TEST_GPTOSS_SINK=1
            ;;
        *)
            ;;
    esac
done

run_exe() {
    set +ex
    $EXE $@
    local ret=$?
    if [ $ret -ne 0 ] ; then
        echo "$EXE_NAME $*" >> $CURR_FAILS_FILE
    fi
    set -ex
}

run_fp16_bf16_tests() {
    local NUM_SPLITS="1"
    local PAGE_BLOCK_SIZE="0"
    local CACHE_BATCH_IDX="0"

    if [ $TEST_SPLITKV -eq 1 ] ; then
        NUM_SPLITS="$NUM_SPLITS 2 3"
        PAGE_BLOCK_SIZE="$PAGE_BLOCK_SIZE 128"
        CACHE_BATCH_IDX="$CACHE_BATCH_IDX 1"
    fi

    for prec in "fp16" "bf16" ; do
    for mode in 1 0 ; do
    for perm in 0 1 ; do
    for hdim in 32 64 128 256 ; do
    for lse in 0 1 ; do
    for bias in "n" "e" "a" ; do
    for p_drop in 0.0 0.2 ; do
    # gfx125 only generates dropout instances with LSE.
    if [[ "$GPU_arch" == gfx125* && "$lse" == 0 && "$p_drop" != 0.0 ]]; then
        continue
    fi
    for num_splits in $NUM_SPLITS ; do
    for page_block_size in $PAGE_BLOCK_SIZE ; do
    for cache_batch_idx in $CACHE_BATCH_IDX ; do

    # run_exe -prec=$prec -mode=$mode -b=1 -h=1 -d=$hdim -s=1024 -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm  -num_splits=$num_splits -page_block_size=$page_block_size -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=2 -h=2 -h_k=1 -d=16    -d_v=$hdim -s=55   -s_k=256            -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm                -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=1 -h=3        -d=$hdim            -s=100  -s_k=51             -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm                -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=2 -h=1        -d=16    -d_v=$hdim -s=99   -s_k=256            -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm -mask=1        -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=1 -h=2 -h_k=1 -d=$hdim            -s=1024 -s_k=256            -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm -mask=2        -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=2 -h=1        -d=$hdim -d_v=24    -s=3    -s_k=99             -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm -mask=2        -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=3 -h=2 -h_k=1 -d=$hdim            -s=200  -s_k=520            -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm -mask=t:128,30 -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=2 -h=1        -d=$hdim            -s=99   -s_k=32             -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm -mask=b:4,35   -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=1 -h=2 -h_k=1 -d=$hdim            -s=33   -s_k=0              -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm -mask=2        -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS
    run_exe -prec=$prec -mode=$mode -b=1 -h=2 -h_k=1 -d=$hdim            -s=1    -s_k=10  -s_kpad=32 -bias=$bias -p_drop=$p_drop -lse=$lse -iperm=$perm -operm=$perm -mask=2        -num_splits=$num_splits -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -kname=$KNAME $COMMON_ARGS

    done ; done ; done ; done ; done
    done ; done ; done ; done ; done
}

run_fp8bf16_tests() {
    for perm in 0 1 ; do
    for b in 1 2 ; do
    for hdim in 64 128 256 ; do
    for scale in 1 2; do

    $EXE -prec=fp8bf16 -init=3 -b=$b -h=1 -d=$hdim -s=128 -iperm=$perm -operm=$perm -vlayout=r -qscale=$scale -kname=$KNAME $COMMON_ARGS

    done ; done ; done ; done
}

run_fp8_tests() {
    for perm in 0 1 ; do
    for b in 1 2 ; do
    for hdim in 128 ; do

    $EXE -prec=fp8 -init=3 -b=$b -h=1 -d=$hdim -s=128 -iperm=$perm -operm=$perm -vlayout=r -qscale=1 -kname=$KNAME $COMMON_ARGS

    done ; done ; done
}

# perhead is only generated for gfx125x, and the example exits non-zero when an instance is
# missing, so this cannot be folded into run_fp8bf16_tests without breaking the other targets.
run_gfx125_qscale_tests() {
    # hdim 256 is left out: only qr_tdm_fp8_sched serves it, and the QuantScaleHdim256 gtests cover it
    for prec in fp8 fp8bf16 ; do
    for scale in n pt ph bs ; do
    for mode in 0 1 ; do
    for hdim in 64 128 ; do
    for perm in 0 1 ; do

    # init=3 fills up to the fp8 maximum, which only stands for a real tensor when a descale
    # maps it back to qkv_max. With no descale the logits reach ~3e5 in the exp2 domain and
    # the softmax collapses to an argmax, where half an fp32 ulp of the row max is worth 1%.
    if [ "$scale" = "n" ] ; then init=0 ; else init=3 ; fi

    run_exe -prec=$prec -init=$init -mode=$mode -b=2 -h=2 -h_k=1 -d=$hdim -s=99 -s_k=256 -iperm=$perm -operm=$perm -vlayout=r -qscale=$scale -kname=$KNAME $COMMON_ARGS

    done ; done ; done ; done ; done
}

run_fp16_appendkv_tests() {
    for s in $(seq 63 1 65) ; do
    for s_k in 65 129 ; do
    for s_knew in 0 64 $s_k ; do
    for hdim in 32 64 128 256 ; do
    for ri in 0 1 ; do
    for rdim in 0 16 32 $hdim ; do
    for page_block_size in 0 128 ; do
    for cache_batch_idx in 0 1 ; do

    run_exe -prec=fp16 -b=3 -h=3 -d=$hdim -s=$s -s_k=$s_k -s_knew=$s_knew -rotary_dim=$rdim -rotary_interleaved=$ri -page_block_size=$page_block_size -cache_batch_idx=$cache_batch_idx -iperm=1 -operm=1 -kname=1 $COMMON_ARGS

    done ; done ; done ; done ; done
    done ; done ; done
}

run_padding_smoke_tests() {
    # Padding-only smoke tests for batch/group mode using COMMON_ARGS
    local prec="fp16"

    # Batch mode: padding via effective lengths (exclude PAD)
    # Use lse=1 to select a non-trload kernel and avoid overly strict tolerance mismatches
    local base_batch="-prec=$prec -mode=0 -b=4 -h=16 -h_k=16 -d=128 -s=1024 -bias=n -mask=0 -lse=1 -iperm=0 -operm=0 -vlayout=r -kname=$KNAME $COMMON_ARGS"
    # low pad (≈90–95% effective)
    $EXE $base_batch -q_eff_lens=1024,960,992,896 -kv_eff_lens=1024,960,992,896
    # medium pad (≈60–75% effective)
    $EXE $base_batch -q_eff_lens=896,768,512,640 -kv_eff_lens=896,768,512,640
    # high pad (≈30–40% effective)
    $EXE $base_batch -q_eff_lens=512,384,256,320 -kv_eff_lens=512,384,256,320

    # Group mode: padding via physical stride along seqlen
    local seqlens_q="1024,768,512,256"
    local seqlens_k="1024,768,512,256"
    local base_group="-prec=$prec -mode=1 -b=4 -h=16 -h_k=16 -d=128 -s=$seqlens_q -s_k=$seqlens_k -bias=n -mask=0 -lse=0 -iperm=0 -operm=0 -vlayout=r -kname=$KNAME $COMMON_ARGS"
    # low physical pad
    $EXE $base_group -s_qpad=1152,896,576,320 -s_kpad=1152,896,576,320
    # medium physical pad
    $EXE $base_group -s_qpad=1536,1152,768,384 -s_kpad=1536,1152,768,384
    # high physical pad
    $EXE $base_group -s_qpad=2048,1536,1024,512 -s_kpad=2048,1536,1024,512
}

run_padding_basic_boundary_tests() {
    # Basic padding and boundary tests (reference: smoke_test_fwd_pad.sh)
    local prec
    local perm

    # Group mode: Q&K padded with per-batch different strides
    for prec in fp16 bf16 ; do
      for perm in 0 1 ; do
        $EXE -prec=$prec -mode=1 -b=2 -h=2 -h_k=1 -d=16 -d_v=32 \
             -s=55 -s_k=256 -s_qpad=64,60 -s_kpad=272,260 \
             -bias=n -p_drop=0.0 -lse=0 -iperm=$perm -operm=$perm \
             -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS
      done
    done

    # slightly larger, uneven padding strides
    for prec in fp16 bf16 ; do
      for perm in 0 1 ; do
        $EXE -prec=$prec -mode=1 -b=3 -h=2 -h_k=1 -d=64 -d_v=64 \
             -s=50,60,40 -s_k=128,256,192 -s_qpad=64,64,64 -s_kpad=160,288,224 \
             -bias=n -p_drop=0.0 -lse=1 -iperm=$perm -operm=$perm \
             -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS
      done
    done

    # only K padded; Q unpadded
    for prec in fp16 bf16 ; do
      for perm in 0 1 ; do
        $EXE -prec=$prec -mode=1 -b=2 -h=2 -h_k=1 -d=32 -d_v=64 \
             -s=55 -s_k=256 -s_kpad=272,260 \
             -bias=n -p_drop=0.0 -lse=1 -iperm=$perm -operm=$perm \
             -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS
      done
    done

    # use cu_seqlen overrides to skip tail PAD
    for prec in fp16 bf16 ; do
      for perm in 0 1 ; do
        $EXE -prec=$prec -mode=0 -b=4 -h=8 -h_k=8 -d=128 -s=3 -s_k=3 \
             -q_eff_lens=1,2,1,2 -kv_eff_lens=1,2,1,2 \
             -bias=n -p_drop=0.0 -lse=1 -iperm=$perm -operm=$perm \
             -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS

        $EXE -prec=$prec -mode=0 -b=2 -h=2 -h_k=1 -d=32 -d_v=64 -s=64 -s_k=256 \
             -q_eff_lens=55,60 -kv_eff_lens=200,256 \
             -bias=n -p_drop=0.0 -lse=0 -iperm=$perm -operm=$perm \
             -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS
      done
    done

    # no padding (equal), mixed Q/KV, all len=1
    for prec in fp16 bf16 ; do
      $EXE -prec=$prec -mode=0 -b=4 -h=8 -d=64 -s=128 -s_k=128 \
           -q_eff_lens=128,128,128,128 -kv_eff_lens=128,128,128,128 \
           -bias=n -p_drop=0.0 -lse=1 -kname=$KNAME $COMMON_ARGS

      $EXE -prec=$prec -mode=0 -b=4 -h=8 -d=64 -s=128 -s_k=128 \
           -q_eff_lens=10,20,30,40 -kv_eff_lens=40,30,20,10 \
           -bias=n -p_drop=0.0 -lse=1 -kname=$KNAME $COMMON_ARGS

      $EXE -prec=$prec -mode=0 -b=4 -h=8 -d=64 -s=128 -s_k=128 \
           -q_eff_lens=1,1,1,1 -kv_eff_lens=1,1,1,1 \
           -bias=n -p_drop=0.0 -lse=1 -kname=$KNAME $COMMON_ARGS
    done

    # highly variable logical lengths
    for prec in fp16 bf16 ; do
      $EXE -prec=$prec -mode=1 -b=4 -h=4 -d=32 \
           -s=1,127,3,65 -s_k=1,127,3,65 -s_kpad=128 \
           -bias=n -p_drop=0.0 -lse=1 -kname=$KNAME $COMMON_ARGS
    done

    # GQA + Alibi + Causal mask (keep vlayout row-major for fp16/bf16
    for prec in fp16 bf16 ; do
      $EXE -prec=$prec -mode=1 -b=2 -h=16 -h_k=4 -d=128 \
           -s=256,129 -s_k=256,129 -s_kpad=256 \
           -bias=a -mask=t -lse=1 -iperm=0 -operm=0 -vlayout=r \
           -kname=$KNAME $COMMON_ARGS
    done
}

# Sink-specific mask pattern tests (sliding window + sink token).
run_sink_mask_tests() {
    # window_size[2,0], sink_size=2  (top-left causal + sink)
    #    before:              after:
    #    1 * * * * * * *      1 * * * * * * *
    #    1 1 * * * * * *      1 1 * * * * * *
    #    1 1 1 * * * * *      1 1 1 * * * * *
    #    * 1 1 1 * * * *      1 1 1 1 * * * *
    #    * * 1 1 1 * * *      1 1 1 1 1 * * *
    #    * * * 1 1 1 * *      1 1 * 1 1 1 * *
    #    * * * * 1 1 1 *      1 1 * * 1 1 1 *
    #    * * * * * 1 1 1      1 1 * * * 1 1 1
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=512   -s_k=512   -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=t:2,0,2
    run_exe -prec=bf16 -mode=0 -b=2 -h=2 -d=128 -d_v=128 -s=512   -s_k=512   -bias=n -lse=0 -iperm=1 -operm=1 -vlayout=r -num_splits=1 -page_block_size=128   -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=t:2,0,2

    # window_size[0,3], sink_size=2  (top-left + sink)
    #    before:              after:
    #    1 1 1 1 * * * *      1 1 1 1 * * * *
    #    * 1 1 1 1 * * *      1 1 1 1 1 * * *
    #    * * 1 1 1 1 * *      1 1 1 1 1 1 * *
    #    * * * 1 1 1 1 *      1 1 * 1 1 1 1 *
    #    * * * * 1 1 1 1      1 1 * * 1 1 1 1
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=1024  -s_k=1024  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=t:0,3,2
    run_exe -prec=bf16 -mode=1 -b=2 -h=2 -d=128 -d_v=128 -s=1024  -s_k=1024  -bias=n -lse=0 -iperm=1 -operm=1 -vlayout=r -num_splits=1 -page_block_size=128   -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=t:0,3,2

    # window_size[1,0], sink_size=2  (bottom-right + sink)
    #    before:              after:
    #    * * 1 1 * * * *      1 1 1 1 * * * *
    #    * * * 1 1 * * *      1 1 * 1 1 * * *
    #    * * * * 1 1 * *      1 1 * * 1 1 * *
    #    * * * * * 1 1 *      1 1 * * * 1 1 *
    #    * * * * * * 1 1      1 1 * * * * 1 1
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=4096  -s_k=4096  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:1,0,2
    run_exe -prec=bf16 -mode=0 -b=2 -h=4 -d=128 -d_v=128 -s=2048  -s_k=2048  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:1,0,2

    # window_size[2,0], sink_size=2  (bottom-right, group mode + sink)
    run_exe -prec=fp16 -mode=1 -b=1 -h=1 -d=128 -d_v=128 -s=8192  -s_k=8192  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:2,0,2
    run_exe -prec=bf16 -mode=1 -b=2 -h=2 -d=128 -d_v=128 -s=4096  -s_k=4096  -bias=n -lse=0 -iperm=1 -operm=1 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:2,0,2

    # window_size[-1,1], sink_size=2  (bottom-right, large seqlen + sink)
    run_exe -prec=fp16 -mode=1 -b=1 -h=1 -d=128 -d_v=128 -s=16384 -s_k=16384 -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:-1,1,2
    run_exe -prec=bf16 -mode=1 -b=1 -h=2 -d=128 -d_v=128 -s=8192  -s_k=8192  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=128 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:-1,1,2

    # Sink->normal window-jump regressions (qr_async, qr_tdm). Need
    # page_block_size=0 -- =128 above dispatches the unaffected paged pipeline.

    # qr_async: jump was dead code (gated after i_total_loops++)
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=512   -s_k=512   -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=t:2,0,2
    run_exe -prec=bf16 -mode=0 -b=2 -h=2 -d=128 -d_v=128 -s=512   -s_k=512   -bias=n -lse=0 -iperm=1 -operm=1 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=t:2,0,2
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=4096  -s_k=4096  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:1,0,2
    run_exe -prec=bf16 -mode=0 -b=2 -h=4 -d=128 -d_v=128 -s=2048  -s_k=2048  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:1,0,2
    run_exe -prec=fp16 -mode=1 -b=1 -h=1 -d=128 -d_v=128 -s=8192  -s_k=8192  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:2,0,2

    # qr_tdm (gfx1250 only, prefill s>=2048): ping-pong K/V prefetch jumped late,
    # reading stale pre-jump tiles. Falls back to qr_async on gfx950, covered above.
    # The third mask field is the sink size, and num_sink_loop = ceil(sink / kN0)
    # with kN0=64 at d=128, so these three (sink=2) all give num_sink_loop==1 and
    # reach only the prologue jump.
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=2048  -s_k=2048  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=t:2,0,2
    run_exe -prec=bf16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=4096  -s_k=4096  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:1,0,2
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=8192  -s_k=8192  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:2,0,2

    # sink 80 and 150 span 2 and 3 kN0=64 tiles, so num_sink_loop reaches 2 and 3
    # and the mainloop jump (i_total_loops == num_sink_loop - 2) is exercised. The
    # sink=2 cases above never reach it.
    run_exe -prec=bf16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=4096  -s_k=4096  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:1,0,80
    run_exe -prec=fp16 -mode=0 -b=1 -h=1 -d=128 -d_v=128 -s=8192  -s_k=8192  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -num_splits=1 -page_block_size=0 -cache_batch_idx=0 -kname=$KNAME $COMMON_ARGS -mask=b:2,0,150
}

# init_sink tests: validate sink token initialization across prec/hdim/mode.
run_sink_init_tests() {
    for prec in "fp16" "bf16" ; do
    for hdim in 64 128 256 ; do
    for mode in 0 1 ; do
    for mask in 0 1 ; do
        run_exe -prec=$prec -mode=$mode -b=1 -h=2 -d=$hdim -d_v=$hdim -s=512  -s_k=512  -bias=n -lse=0 -iperm=0 -operm=0 -vlayout=r -kname=$KNAME $COMMON_ARGS -init_sink=1 -mask=$mask
        run_exe -prec=$prec -mode=$mode -b=2 -h=4 -d=$hdim -d_v=$hdim -s=1024 -s_k=1024 -bias=n -lse=0 -iperm=1 -operm=1 -vlayout=r -kname=$KNAME $COMMON_ARGS -init_sink=1 -mask=$mask
    done
    done
    done
    done
}

# max_logits tests: -max_logits=1 also checks the stored per-row max logits against the host reference.
run_max_logits_tests() {
    for prec in "fp16" "bf16" ; do
    for mode in 0 1 ; do
    for hdim in 64 128 256 ; do
    for mask in 0 1 2 ; do
        run_exe -prec=$prec -mode=$mode -b=2 -h=2 -h_k=1 -d=$hdim -s=1000 -s_k=1037 -bias=n -lse=1 -max_logits=1 -iperm=1 -operm=1 -mask=$mask -kname=$KNAME $COMMON_ARGS
    done
    done
    done
    done
    for mode in 0 1 ; do
        run_exe -prec=bf16 -mode=$mode -b=2 -h=16 -d=128 -s=1024 -bias=n -lse=1 -max_logits=1 -mask=1 -kname=$KNAME $COMMON_ARGS
        run_exe -prec=bf16 -mode=$mode -b=2 -h=16 -d=128 -s=16 -s_k=1024 -bias=n -lse=1 -max_logits=1 -mask=2 -kname=$KNAME $COMMON_ARGS
        run_exe -prec=bf16 -mode=$mode -b=2 -h=4 -d=128 -s=16 -s_k=1024 -bias=n -lse=1 -max_logits=1 -mask=0 -kname=$KNAME $COMMON_ARGS
        run_exe -prec=bf16 -mode=$mode -b=2 -h=4 -d=128 -s=1024 -bias=n -lse=1 -max_logits=1 -mask=t:128,0 -kname=$KNAME $COMMON_ARGS
        run_exe -prec=bf16 -mode=$mode -b=2 -h=2 -h_k=1 -d=128 -s=1037 -s_k=512 -bias=n -lse=1 -max_logits=1 -mask=2 -kname=$KNAME $COMMON_ARGS
        run_exe -prec=bf16 -mode=$mode -b=1 -h=2 -h_k=1 -d=128 -s=33 -s_k=0 -bias=n -lse=1 -max_logits=1 -mask=2 -kname=$KNAME $COMMON_ARGS
        run_exe -prec=bf16 -mode=$mode -b=2 -h=4 -d=128 -s=16 -s_k=0 -bias=n -lse=1 -max_logits=1 -mask=0 -kname=$KNAME $COMMON_ARGS
    done
    run_exe -prec=bf16 -mode=1 -b=3 -h=4 -h_k=1 -d=128 -s=777 -s_k=333 -bias=n -lse=1 -max_logits=1 -mask=b:50,0 -kname=$KNAME $COMMON_ARGS
    run_exe -prec=bf16 -mode=1 -b=4 -h=4 -d=128 -s=1024,768,512,256 -s_k=1024,768,512,256 -s_qpad=1152,896,576,320 -s_kpad=1152,896,576,320 -bias=n -lse=1 -max_logits=1 -mask=1 -kname=$KNAME $COMMON_ARGS
}

set -x

run_fp16_bf16_tests
run_padding_smoke_tests
run_padding_basic_boundary_tests
case "$GPU_arch" in
    gfx125*)
        run_gfx125_qscale_tests
        ;;
    *)
        run_fp8bf16_tests
        run_fp8_tests
        ;;
esac
case "$GPU_arch" in
    gfx9*)
        run_max_logits_tests
        ;;
esac
if [ $TEST_STREAM_SINK -eq 1 ] ; then
    run_sink_mask_tests
fi

if [ $TEST_GPTOSS_SINK -eq 1 ] ; then
    run_sink_init_tests
fi

if [ $TEST_APPENDKV -eq 1 ] ; then
    run_fp16_appendkv_tests
fi

set +x

new_fails_count=0
known_fails_count=0
if [ -f $KNOWN_FAILS_FILE ] ; then
    echo "Comparing current fails ($CURR_FAILS_FILE) against known fails ($KNOWN_FAILS_FILE):"
    while IFS= read -r line; do
        if grep -Fxq "$line" $KNOWN_FAILS_FILE; then
            echo "Known fail: $line"
            known_fails_count=$(($known_fails_count + 1))
        else
            echo "New fail: $line"
            new_fails_count=$(($new_fails_count + 1))
        fi
    done < $CURR_FAILS_FILE
else
    new_fails_count=$(wc -l < $CURR_FAILS_FILE)
    echo "No known fails file, all fails ($new_fails_count) are new:"
    cat $CURR_FAILS_FILE
fi
echo "New fails count: $new_fails_count; Known fails count: $known_fails_count"
exit $(($new_fails_count != 0))
