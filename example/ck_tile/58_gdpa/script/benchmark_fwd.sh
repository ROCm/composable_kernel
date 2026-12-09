#!/bin/sh
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Benchmarks of the GDPA forward example: the plain kernels and the fused pre-norm block
# over query heads, keys and data types. Run from the CK root or the build directory.
#   GDPA_BENCH_PRECS  data types (default "fp16 bf16")
EXE="$(find . -name tile_example_gdpa_fwd -type f | head -n 1)"
VALID=0
PRECS=${GDPA_BENCH_PRECS:-fp16 bf16}

for prec in $PRECS; do
    for nhead in 3 6 12; do
        for keys in 128 256 1024; do
            for mode in 0 1; do
                $EXE -prec=$prec -mode=$mode -b=768 -h=$nhead -s=5252 -s_k=$keys -v=$VALID
                $EXE -prec=$prec -mode=$mode -b=768 -h=$nhead -s=5252 -s_k=$keys -v=$VALID \
                    -prenorm=1
                $EXE -prec=$prec -mode=$mode -b=768 -h=$nhead -s=5252 -s_k=$keys -v=$VALID \
                    -prenorm=1 -norm_weights=1 -prenorm_residual=1
            done
        done
    done
    # the other activations, one a head
    $EXE -prec=$prec -mode=1 -b=768 -h=3 -s=5252 -s_k=256 -v=$VALID -act=silu
    $EXE -prec=$prec -mode=1 -b=768 -h=3 -s=5252 -s_k=256 -v=$VALID -act_heads=relu,silu,gelu
done
