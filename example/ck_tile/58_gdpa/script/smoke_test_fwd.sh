#!/bin/bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Runs tile_example_gdpa_fwd against its CPU reference over the kernels of the example: the
# rotating kernel, the K/V-resident one and the fused norms. Run it from the CK root or its build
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
        # the rotating kernel: small grids, MHA and MQA, keys around a key tile
        for heads in "-h=3" "-h=4 -h_k=1"; do
            run -prec=$prec -mode=$mode -b=2 $heads -s=300 -s_k=33
            run -prec=$prec -mode=$mode -b=3 $heads -s=1000 -s_k=500
        done
        # the K/V-resident kernel: a grid that fills the GPU twice over, up to 384 keys
        out=$(run -prec=$prec -mode=$mode -b=768 -h=3 -s=1600 -s_k=256)
        echo "$out"
        case "$out" in
            *_resident_*) ;;
            *) echo "not the resident kernel" >&2; exit 1 ;;
        esac
        # Q encoding tables, added to Q in the kernel: keys rotating (with a mask and another
        # activation too) and resident
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=500 -q_enc=2
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=200 -q_enc=5 -act=relu -mask=b
        run -prec=$prec -mode=$mode -b=768 -h=3 -s=1600 -s_k=256 -q_enc=1
        # ... and under the fused norms: keys staged, and the residual on six heads (a cluster
        # of two workgroups)
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=1100 -s_k=100 -prenorm=1 -q_enc=2
        run -prec=$prec -mode=$mode -b=3 -h=6 -s=300 -s_k=300 -prenorm=1 -norm_weights=1 \
            -prenorm_residual=1 -q_enc=3
        # the fused norms, the pre-norm block (the layer norm, the Q residual, the RMS norm):
        # keys staged (65 to 128, long batches) and rotating, without and with the norms' weights
        norms="-prenorm=1"
        for keys in 100 300; do
            run -prec=$prec -mode=$mode -b=3 -h=3 -s=1100 -s_k=$keys $norms
            run -prec=$prec -mode=$mode -b=3 -h=3 -s=1100 -s_k=$keys $norms -norm_weights=1 \
                -norm_eps=1e-3
            # (the residual Q itself: kept in LDS)
            run -prec=$prec -mode=$mode -b=3 -h=3 -s=1100 -s_k=$keys $norms -norm_weights=1 \
                -prenorm_residual=1
        done
        # other head counts: fewer than a workgroup's three teams, and clusters of workgroups
        # (two, and four with the last one not full)
        for heads in 1 2 6 11; do
            run -prec=$prec -mode=$mode -b=40 -h=$heads -s=300 -s_k=100 -prenorm=1
        done
        run -prec=$prec -mode=$mode -b=40 -h=8 -h_k=2 -s=300 -s_k=300 -prenorm=1 -norm_weights=1 -prenorm_residual=1
        # the other activations (one a head too), a scale past the activations, and masks: causal
        # and a window, on the plain kernel and under the fused norms
        for act in "-act=relu" "-act=silu -out_scale=0.5" "-act_heads=gelu,hardswish,fast_gelu"; do
            for mask in "" "-mask=b" "-mask=t:20,5"; do
                run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=200 -scale=0.0625 $act $mask
                run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=200 -scale=0.0625 $act $mask \
                    -prenorm=1
            done
        done
    done
done
# a bit mask of (query, key) pairs: every pair on its own, whole key tiles (the key tiles at a query
# tile's ends skipped), with a window and under the fused norms
for prec in $PRECS; do
    for mode in 0 1; do
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=900 -scale=0.0625 -attn_mask=0.5
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=900 -scale=0.0625 -attn_mask=0.5,block \
            -act=relu
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=200 -scale=0.0625 -attn_mask=0.3 -mask=b
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=300 -s_k=300 -scale=0.0625 -attn_mask=0.5,holes \
            -prenorm=1 -norm_weights=1 -prenorm_residual=1
    done
done
# the context / target mask: queries and keys the same positions, the keys the context alone,
# with a window and a bit mask, under the fused norms
for prec in $PRECS; do
    for mode in 0 1; do
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=700 -s_k=700 -scale=0.0625 -mask=c:300,causal,self
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=500 -s_k=100 -scale=0.0625 -mask=c:300,causal,self
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=700 -s_k=700 -scale=0.0625 \
            -mask=t:200,50+c:300,self -attn_mask=0.5 -act=relu
        run -prec=$prec -mode=$mode -b=3 -h=3 -s=600 -s_k=600 -scale=0.0625 -mask=c:150,causal,self \
            -prenorm=1 -norm_weights=1 -prenorm_residual=1
    done
done
# jagged batches (group mode), a batch without keys and one without queries
for prec in $PRECS; do
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=100,128,0,64
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=100,128,0,64 -prenorm=1
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=100,128,0,64 -prenorm=1 -norm_weights=1
    run -prec=$prec -mode=1 -b=4 -h=3 -s=700,0,129,1000 -s_k=300,128,0,64 -prenorm=1 -norm_weights=1 -prenorm_residual=1
done

echo "GDPA forward smoke test passed"
