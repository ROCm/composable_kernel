#!/bin/bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Runs tile_example_gdpa_fwd against its CPU reference over the kernels of the example: the
# q-loop, the K/V-resident one and the fused norms. Run it from the CK root or its build
# directory, on a gfx1250 GPU; it fails on the first case that is not valid.
# GDPA_SMOKE_PRECS: the data types to run (default: "fp16 bf16"), for a build whose
# GDPA_FWD_INSTANCE_FILTER left some out.
set -euo pipefail

EXE_NAME=tile_example_gdpa_fwd
EXE="$(find . -name $EXE_NAME -type f | head -n 1)"
if [ -z "$EXE" ]; then
    echo "$EXE_NAME not found: build it first" >&2
    exit 1
fi

COMMON_ARGS='-v=1 -warmup=0 -repeat=1 -kname=1'

run() {
    echo "$EXE $COMMON_ARGS $*"
    $EXE $COMMON_ARGS "$@"
}

PRECS=${GDPA_SMOKE_PRECS:-"fp16 bf16"}

for prec in $PRECS; do
    for mode in 0 1; do
        # the q-loop: small grids, MHA and MQA, keys around a key tile
        for heads in "-h=3" "-h=4 -h_k=1"; do
            run -prec=$prec -mode=$mode -b=2 $heads -s=300 -s_k=33
            run -prec=$prec -mode=$mode -b=3 $heads -s=1000 -s_k=500
        done
        # the K/V-resident kernel: a grid that fills the GPU twice over, up to 384 keys
        out=$(run -prec=$prec -mode=$mode -b=768 -h=3 -s=200 -s_k=256)
        echo "$out"
        case "$out" in
            *_resident_*) ;;
            *) echo "not the resident kernel" >&2; exit 1 ;;
        esac
        # the fused norms: keys staged (up to 128) and streaming, each combination
        for norms in "" "-q_residual=1" "-layernorm=1" "-q_residual=1 -layernorm=1"; do
            for keys in 100 300; do
                run -prec=$prec -mode=$mode -b=3 -h=3 -s=700 -s_k=$keys -rms_norm=1 $norms
                run -prec=$prec -mode=$mode -b=3 -h=3 -s=700 -s_k=$keys -rms_norm=1 $norms \
                    -norm_weights=1 -norm_residual=1 -norm_eps=1e-3
                # (the residual Q itself: kept in LDS)
                run -prec=$prec -mode=$mode -b=3 -h=3 -s=700 -s_k=$keys -rms_norm=1 $norms \
                    -norm_weights=1 -norm_residual=2
            done
        done
    done
done
# jagged batches (group mode), a batch without keys and one without queries
for prec in $PRECS; do
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=100,128,0,64
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=100,128,0,64 -rms_norm=1 -q_residual=1
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=300,128,0,64 -rms_norm=1 -q_residual=1 \
        -layernorm=1 -norm_weights=1 -norm_residual=1
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=300,128,0,64 -rms_norm=1 -q_residual=1 \
        -layernorm=1 -norm_weights=1 -norm_residual=2
done

echo "GDPA forward smoke test passed"
