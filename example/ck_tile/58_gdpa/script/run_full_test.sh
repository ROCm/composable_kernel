#!/bin/bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

#
# in order to run this script you'd first need to build the tile_example_gdpa_fwd executable in ../build/bin/
#
# run the script as "./run_full_test.sh <tag for your test environment> <branch name> <host name> <gpu_arch>
# input arguments:
# environment tag  : a string describing the specifics of your test environment
# branch name      : name of the branch in git repo (git status | grep -e 'On branch')
# host name        : $hostname
# gpu architecture: gfx1250

set -euo pipefail

#get the command line arguments:
export env_type=$1
echo 'Environment type: ' $env_type
export branch=$2
echo 'Branch name: ' $branch
export host_name=$3
echo 'Host name: ' $host_name
export GPU_arch=$4
echo 'GPU_arch: ' $GPU_arch

#run verification tests
time example/ck_tile/58_gdpa/script/smoke_test_fwd.sh

#... and the gtest, where the build has it (a regression test: no other stage runs it on gfx1250)
GTEST="$(find . -name test_ck_tile_gdpa_fwd -type f | head -n 1)"
if [ -n "$GTEST" ]; then
    time "$GTEST"
fi
