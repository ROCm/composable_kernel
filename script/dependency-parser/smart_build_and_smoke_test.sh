#!/bin/bash
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Smart Build and Smoke Test Execution Script
#
# Variant of smart_build_and_test.sh that runs only SMOKE_TEST-labeled tests
# and skips REGRESSION_TEST-labeled tests. Intended for targets where regression
# tests would take too long (e.g. gfx1250 on the full-build path).
#
# In "full build" mode (cache expired, build infra changed) this script still
# only runs the SMOKE_TEST-labeled tests affected by the current PR diff — the
# full build is used to regenerate build artifacts, NOT as a signal to run all
# smoke tests.
# Exception: nightly/scheduled builds (FORCE_CI=true) or manual overrides
# (DISABLE_SMART_BUILD=true) run `ninja smoke` (the full smoke suite).
#
# Exit codes:
#   0 = Success
#   1 = Build or test failure
#
# Environment variables:
#   WORKSPACE_ROOT - Path to workspace root
#   BUILD_DIR - Build directory (defaults to current directory)
#   PARALLEL - Number of parallel jobs for dependency analysis (default: 32)
#   NINJA_JOBS - Number of ninja parallel jobs (required)
#   BASE_BRANCH - Base branch for PR diff comparison (default: develop)
#   ARCH_NAME - Architecture name for trace files (required if PROCESS_NINJA_TRACE=true)
#   PROCESS_NINJA_TRACE - Set to "true" to process ninja build traces (default: false)
#   NINJA_FTIME_TRACE - Set to "true" to run ClangBuildAnalyzer (default: false)
#   FORCE_CI - Set to "true" for nightly/scheduled builds (runs full smoke suite)
#   DISABLE_SMART_BUILD - Set to "true" to force full build and full smoke suite

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$(pwd)}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd ${BUILD_DIR}/.. && pwd)}"
PARALLEL="${PARALLEL:-32}"
PROCESS_NINJA_TRACE="${PROCESS_NINJA_TRACE:-false}"
NINJA_FTIME_TRACE="${NINJA_FTIME_TRACE:-false}"
BASE_BRANCH="${BASE_BRANCH:-develop}"

# Validate required parameters
if [ -z "$NINJA_JOBS" ]; then
    echo "Error: NINJA_JOBS environment variable is required"
    exit 1
fi

if [ "$PROCESS_NINJA_TRACE" = "true" ] && [ -z "$ARCH_NAME" ]; then
    echo "Error: ARCH_NAME environment variable is required when PROCESS_NINJA_TRACE=true"
    exit 1
fi

echo "========================================="
echo "Smart Build and Smoke Test Execution"
echo "========================================="
echo "BUILD_DIR: ${BUILD_DIR}"
echo "WORKSPACE_ROOT: ${WORKSPACE_ROOT}"
echo "NINJA_JOBS: ${NINJA_JOBS}"
echo "BASE_BRANCH: ${BASE_BRANCH}"
echo "PROCESS_NINJA_TRACE: ${PROCESS_NINJA_TRACE}"
echo "NINJA_FTIME_TRACE: ${NINJA_FTIME_TRACE}"
echo "-----------------------------------------"

cd "${BUILD_DIR}"

# ── Shared helpers ────────────────────────────────────────────────────────────

_process_ninja_trace() {
    if [ "$PROCESS_NINJA_TRACE" = "true" ]; then
        echo ""
        echo "Processing ninja build trace..."
        python3 ../script/ninja_json_converter.py .ninja_log --legacy-format --output ck_build_trace_${ARCH_NAME}.json
        python3 ../script/parse_ninja_trace.py ck_build_trace_${ARCH_NAME}.json

        if [ "$NINJA_FTIME_TRACE" = "true" ]; then
            echo "Running ClangBuildAnalyzer..."
            /ClangBuildAnalyzer/build/ClangBuildAnalyzer --all . clang_build.log
            /ClangBuildAnalyzer/build/ClangBuildAnalyzer --analyze clang_build.log > clang_build_analysis_${ARCH_NAME}.log
        fi
    fi
}

# -L SMOKE_TEST intersects the affected-test regex with the SMOKE_TEST label,
# so regression tests in the affected set are skipped.
_run_selective_smoke_tests() {
    NUM_CHUNKS=$(jq -r '.regex_chunks | length' tests_to_run.json)
    echo "Running ${NUM_CHUNKS} test chunk(s)"

    if [ "$NUM_CHUNKS" -eq 1 ]; then
        TEST_REGEX=$(jq -r '.regex_chunks[0]' tests_to_run.json)
        CTEST_PARALLEL_LEVEL=4 ctest --output-on-failure -R "${TEST_REGEX}" -L "SMOKE_TEST"
    else
        for ((i=0; i<NUM_CHUNKS; i++)); do
            TEST_REGEX=$(jq -r ".regex_chunks[$i]" tests_to_run.json)
            echo "Running test chunk $((i+1))/${NUM_CHUNKS}"
            CTEST_PARALLEL_LEVEL=4 ctest --output-on-failure -R "${TEST_REGEX}" -L "SMOKE_TEST"
        done
    fi
}

# ── Step 1: Run smart-build CI script ─────────────────────────────────────────
echo "Using Smart Build System"
echo ""

export WORKSPACE_ROOT
export PARALLEL
export BASE_BRANCH

if ! bash "${SCRIPT_DIR}/smart_build_ci.sh"; then
    # smart_build_ci.sh exited 1 → full build required.
    # Nightly and manual-override builds run the full smoke suite unchanged.
    if [ "$FORCE_CI" = "true" ] || [ "$DISABLE_SMART_BUILD" = "true" ]; then
        echo "Full build mode - building and testing smoke tests only"
        ninja -j${NINJA_JOBS} smoke
        _process_ninja_trace
        exit 0
    fi

    # Non-nightly full build (e.g. dependency cache expired):
    # Build all targets to regenerate artifacts, then run only PR-affected smoke tests.
    echo "Full build required - rebuilding all targets, then running only PR-affected smoke tests"
    ninja -j${NINJA_JOBS} all
    _process_ninja_trace

    # Regenerate the dependency map from the fresh build artifacts.
    echo ""
    echo "Regenerating dependency map..."
    if [ ! -f "compile_commands.json" ] || [ ! -f "build.ninja" ]; then
        echo "Warning: compile_commands.json or build.ninja not found - falling back to full smoke suite"
        CTEST_PARALLEL_LEVEL=4 ctest --output-on-failure -L "SMOKE_TEST"
        exit 0
    fi

    python3 "${SCRIPT_DIR}/main.py" cmake-parse \
        compile_commands.json \
        build.ninja \
        --workspace-root "${WORKSPACE_ROOT}" \
        --parallel ${PARALLEL} \
        --output enhanced_dependency_mapping.json

    # Select only the tests affected by this PR's diff.
    echo ""
    echo "Selecting PR-affected tests..."
    python3 "${SCRIPT_DIR}/main.py" select \
        enhanced_dependency_mapping.json \
        origin/${BASE_BRANCH} \
        HEAD \
        --ctest-only \
        --output tests_to_run.json

    num_tests=$(jq -r '.tests_to_run | length' tests_to_run.json 2>/dev/null || echo "0")
    echo "Selected ${num_tests} PR-affected test(s)"

    if [ "${num_tests}" -eq 0 ]; then
        echo "✓ No tests affected by changes - skipping test execution"
        exit 0
    fi

    # Explicitly build selected executables: `ninja all` skips targets declared
    # EXCLUDE_FROM_ALL, but --ctest-only selection can still admit them because
    # CTest registration is independent of the default build target.
    FULL_BUILD_TARGETS=$(jq -r '.executables[]' tests_to_run.json | tr '\n' ' ')
    echo "Building selected executables: ${FULL_BUILD_TARGETS}"
    ninja -j${NINJA_JOBS} ${FULL_BUILD_TARGETS}

    echo ""
    echo "Running PR-affected smoke tests..."
    _run_selective_smoke_tests
    echo ""
    echo "✓ Smart build and smoke test execution complete"
    exit 0
fi

# ── Step 2: Selective build mode - read targets ───────────────────────────────
BUILD_TARGETS=$(cat build_targets.txt)

if [ "$BUILD_TARGETS" = "none" ]; then
    echo "✓ No tests affected by changes - skipping build and test execution"
    exit 0
fi

# ── Step 3: Build only affected targets ───────────────────────────────────────
echo "✓ Selective build - building only affected targets"
echo "Building targets: ${BUILD_TARGETS}"
ninja -j${NINJA_JOBS} ${BUILD_TARGETS}

_process_ninja_trace

# ── Step 4: Run affected smoke tests using regex_chunks ───────────────────────
echo ""
echo "Running affected smoke tests..."
_run_selective_smoke_tests

echo ""
echo "✓ Smart build and smoke test execution complete"
exit 0
