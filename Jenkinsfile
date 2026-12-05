// Composable Kernel Jenkins Pipeline
//
// SMART BUILD SYSTEM:
// This pipeline uses intelligent dependency analysis to speed up PR builds while
// maintaining full validation on nightly runs.
//
// How it works:
// 1. PR Builds (Selective):
//    - Configure: cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON (~30s)
//    - Analyze: Parse compile_commands.json + clang -MM for dependencies (~2min)
//    - Select: git diff to find affected tests (~1s)
//    - Build: ninja <affected-tests> only (minutes vs hours)
//    - Test: ctest -R <affected-pattern>
//
// 2. Nightly Builds (Full):
//    - FORCE_CI=true from cron triggers full build
//    - All targets built and tested for validation
//
// 3. Safety Checks:
//    - Forces full build if CMake configuration changes
//    - Forces full build if dependency cache stale (>7 days)
//    - Manual override: set DISABLE_SMART_BUILD=true
//
// Benefits: PR builds 5h -> 30min (typical), nightly builds unchanged
// See: script/dependency-parser/README.md for details
//
def rocmnode(name) {
    return '(rocmtest || miopen) && (' + name + ')'
}

def loadCk() {
    def branch = (params.USE_CURRENT_BRANCH_FOR_CK_GROOVY
        ? (env.CHANGE_BRANCH ?: env.BRANCH_NAME)
        : 'develop')
    library("ck@${branch}")
}
// Compile-only check of the FMHA Python bindings against the current C++ API.
// Defined here because PR builds load ck.groovy from develop by default.
def runFmhaPythonBuildCheck(String arch) {
    ck.checkoutComposableKernel()
    def image = docker.image(params.fmha_python_base_docker)
    withDockerRegistry([credentialsId: "ck_docker_cred", url: ""]) {
        image.pull()
    }
    image.inside() {
        timeout(time: 2, unit: 'HOURS') {
            sh "GPU_ARCHS=${arch} projects/composablekernel/example/ck_tile/01_fmha/script/check_python_build.sh"
        }
    }
}
// The same for the GDPA Python bindings (example/ck_tile/58_gdpa).
def runGdpaPythonBuildCheck(String arch) {
    ck.checkoutComposableKernel()
    def image = docker.image(params.fmha_python_base_docker)
    withDockerRegistry([credentialsId: "ck_docker_cred", url: ""]) {
        image.pull()
    }
    image.inside() {
        timeout(time: 2, unit: 'HOURS') {
            sh "GPU_ARCHS=${arch} projects/composablekernel/example/ck_tile/58_gdpa/script/check_python_build.sh"
        }
    }
}
def showCompilerInfo(boolean deferBinaryInfo = false, String dockerImage = "") {
    def image = dockerImage ?: ck.getDockerImageName()
    def requestedVersion = params.COMPILER_VERSION ?: "ROCm ${params.ROCMVERSION} release"
    def requestedCommit = params.COMPILER_COMMIT ?: "not pinned"

    echo """Compiler configuration:
  Docker image: ${image}
  Compiler executable: ${params.BUILD_COMPILER}
  Requested compiler version: ${requestedVersion}
  Requested compiler commit: ${requestedCommit}"""

    env.COMPILER_INFO_DEFERRED = String.valueOf(deferBinaryInfo)
    if (deferBinaryInfo) {
        echo "Compiler binary details deferred until the Docker image rebuild completes."
        return
    }

    try {
        def imageInfo = ck.pullImage(docker_name: image)
        image = imageInfo[1]

        withEnv([
            "CK_COMPILER_IMAGE=${image}",
            "CK_BUILD_COMPILER=${params.BUILD_COMPILER}"
        ]) {
            sh(
                label: 'Show compiler image ID',
                script: '''#!/bin/bash
                    set -eu
                    docker image inspect --format='Compiler image ID: {{.Id}}' "$CK_COMPILER_IMAGE"
                '''
            )
            withDockerContainer(image: image, args: '') {
                sh(
                    label: 'Show compiler version',
                    script: '''#!/bin/bash
                        set -eu
                        echo "Compiler executable: $CK_BUILD_COMPILER"
                        "$CK_BUILD_COMPILER" --version
                    '''
                )
            }
        }
        env.COMPILER_INFO_DEFERRED = "false"
    }
    catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e) {
        throw e
    }
    catch (Exception e) {
        env.COMPILER_INFO_DEFERRED = "true"
        echo "Compiler binary details are not available yet: ${e.getMessage()}"
    }
}


//launch develop branch daily jobs
CRON_SETTINGS = BRANCH_NAME == "develop" ? '''0 23 * * * % RUN_FULL_QA=true;RUN_CK_TILE_FMHA_TESTS=true;RUN_CK_TILE_GDPA_TESTS=true;RUN_PERFORMANCE_TESTS=true;FORCE_CI=true
                                              0 21 * * * % RUN_GROUPED_CONV_LARGE_CASES_TESTS=true;hipTensor_test=true;BUILD_GFX101=false;BUILD_GFX908=false;BUILD_GFX942=true;BUILD_GFX950=true;RUN_PERFORMANCE_TESTS=true;RUN_ALL_UNIT_TESTS=true;FORCE_CI=true;BUILD_PACKAGES=true
                                              0 17 * * * % BUILD_DOCKER=true;COMPILER_VERSION=therock;USE_SCCACHE=false;NINJA_BUILD_TRACE=true;RUN_ALL_UNIT_TESTS=true;FORCE_CI=true
                                              0 15 * * * % RUN_FULL_QA=true;RUN_CK_TILE_FMHA_TESTS=true;RUN_CK_TILE_GDPA_TESTS=true;RUN_PERFORMANCE_TESTS=true;BUILD_DOCKER=true;COMPILER_VERSION=amd-staging;USE_SCCACHE=false;NINJA_BUILD_TRACE=true;RUN_ALL_UNIT_TESTS=true;FORCE_CI=true
                                              0 13 * * * % BUILD_INSTANCES_ONLY=true;USE_SCCACHE=false;NINJA_BUILD_TRACE=true;FORCE_CI=true
                                              0 11 * * * % RUN_FULL_CONV_TILE_TESTS=true;RUN_AITER_TESTS=true;RUN_FA_TESTS=false;USE_SCCACHE=false;RUN_PERFORMANCE_TESTS=false;FORCE_CI=true
                                              0 22 * * * % RUN_FULL_QA=true;DISABLE_DL_KERNELS=true;RUN_DISPATCHER_PERF_TESTS=true;RUN_DISPATCHER_CORRECTNESS_TESTS=true;RUN_PERFORMANCE_TESTS=true;RUN_ALL_UNIT_TESTS=true;FORCE_CI=true''' : ""
CURRENT_BRANCH_NAME = env.CHANGE_ID ? "refs/pull/${env.CHANGE_ID}/head" : (env.CHANGE_BRANCH ? env.CHANGE_BRANCH : env.BRANCH_NAME)

POLL_SPEC = BRANCH_NAME == "develop" ? 'H H/6 * * *' : ''

pipeline {
    agent none
    triggers {
        parameterizedCron(CRON_SETTINGS)
        pollSCM(POLL_SPEC)
    }
    options {
        skipDefaultCheckout()
        parallelsAlwaysFailFast()
    }
    parameters {
        booleanParam(
            name: "BUILD_DOCKER",
            defaultValue: false,
            description: "Force building docker image (default: false), set to true if docker image needs to be updated.")
        string(
            name: 'USE_CUSTOM_DOCKER',
            defaultValue: '',
            description: 'If you want to use a custom docker image, please specify it here (default: leave blank).')
        string(
            name: 'ROCMVERSION',
            defaultValue: '10.2',
            description: 'Specify which ROCM version to use: 10.2 (default).')
        string(
            name: 'COMPILER_VERSION',
            defaultValue: '',
            description: 'Specify which version of compiler to use: amd-staging, therock, or leave blank (default).')
        string(
            name: 'COMPILER_COMMIT',
            defaultValue: '',
            description: 'Specify which commit of compiler branch to use: leave blank to use the latest commit (default), or use some specific commit of llvm-project branch.')
        string(
            name: 'BUILD_COMPILER',
            defaultValue: '/opt/rocm/llvm/bin/clang++',
            description: 'Build CK with /opt/rocm/bin/hipcc, /llvm-project/build/bin/clang++, or with /opt/rocm/llvm/bin/clang++ (default).')
        booleanParam(
            name: "RUN_FULL_QA",
            defaultValue: false,
            description: "Select whether to run small set of performance tests (default) or full QA")
        booleanParam(
            name: "DISABLE_DL_KERNELS",
            defaultValue: false,
            description: "Select whether to build DL kernels (default: OFF)")
        booleanParam(
            name: "hipTensor_test",
            defaultValue: false,
            description: "Use the CK build to verify hipTensor build and tests (default: OFF)")
        string(
            name: 'hipTensor_branch',
            defaultValue: 'develop',
            description: 'Specify which branch of hipTensor to use (default: develop)')
        booleanParam(
            name: "USE_SCCACHE",
            defaultValue: true,
            description: "Use the sccache for building CK (default: ON)")
        booleanParam(
            name: "DISABLE_SMART_BUILD",
            defaultValue: false,
            description: "Disable smart build system and force full build/test (default: OFF). Smart build uses pre-build dependency analysis for selective testing on PRs, full builds on nightly runs.")
        booleanParam(
            name: "RUN_CPPCHECK",
            defaultValue: false,
            description: "Run the cppcheck static analysis (default: OFF)")
        booleanParam(
            name: "RUN_PERFORMANCE_TESTS",
            defaultValue: false,
            description: "Run the performance tests (default: OFF)")
        booleanParam(
            name: "RUN_GROUPED_CONV_LARGE_CASES_TESTS",
            defaultValue: false,
            description: "Run the grouped conv large cases tests (default: OFF)")
        booleanParam(
            name: "RUN_CONV_COMPREHENSIVE_DATASET",
            defaultValue: false,
            description: "Run comprehensive convolution dataset tests before important changes (default: OFF)")
        booleanParam(
            name: "RUN_CK_TILE_FMHA_TESTS",
            defaultValue: false,
            description: "Run the ck_tile FMHA tests (default: OFF)")
        booleanParam(
            name: "RUN_CK_TILE_GDPA_TESTS",
            defaultValue: false,
            description: "Run the ck_tile GDPA tests on gfx1250 (default: OFF)")
        booleanParam(
            name: "BUILD_INSTANCES_ONLY",
            defaultValue: false,
            description: "Test building instances for various architectures simultaneously (default: OFF)")
        booleanParam(
            name: "BUILD_PACKAGES",
            defaultValue: false,
            description: "Build packages for the libraries and/or ckProfiler (default: OFF)")
        booleanParam(
            name: "BUILD_GFX908",
            defaultValue: false,
            description: "Build CK and run tests on gfx908 (default: OFF)")
        booleanParam(
            name: "BUILD_GFX90A",
            defaultValue: true,
            description: "Build CK and run tests on gfx90a (default: ON)")
        booleanParam(
            name: "BUILD_GFX942",
            defaultValue: true,
            description: "Build CK and run tests on gfx942 (default: ON)")
        booleanParam(
            name: "BUILD_GFX950",
            defaultValue: true,
            description: "Build CK and run tests on gfx950 (default: ON)")
        booleanParam(
            name: "BUILD_GFX101",
            defaultValue: false,
            description: "Build CK and run tests on gfx101 (default: OFF)")
        booleanParam(
            name: "BUILD_GFX103",
            defaultValue: false,
            description: "Build CK and run tests on gfx103 (default: OFF)")
        booleanParam(
            name: "BUILD_GFX11",
            defaultValue: true,
            description: "Build CK and run tests on gfx11 (default: ON)")
        booleanParam(
            name: "BUILD_GFX12",
            defaultValue: true,
            description: "Build CK and run tests on gfx12 (default: ON)")
        booleanParam(
            name: "BUILD_GFX1250",
            defaultValue: true,
            description: "Build CK for gfx1250 (default: ON)")
        booleanParam(
            name: "NINJA_BUILD_TRACE",
            defaultValue: true,
            description: "Generate a ninja build trace (default: ON)")
        booleanParam(
            name: "NINJA_FTIME_TRACE",
            defaultValue: false,
            description: "Generate a detailed time trace (default: OFF)")
        booleanParam(
            name: "RUN_INDUCTOR_TESTS",
            defaultValue: true,
            description: "Run inductor codegen tests (default: ON)")
        booleanParam(
            name: "RUN_CODEGEN_TESTS",
            defaultValue: true,
            description: "Run codegen tests (default: ON)")
        booleanParam(
            name: "RUN_BUILDER_TESTS",
            defaultValue: false,
            description: "Run CK_BUILDER tests (default: OFF)")
        booleanParam(
            name: "RUN_ALL_UNIT_TESTS",
            defaultValue: false,
            description: "Run all unit tests (default: OFF)")
        booleanParam(
            name: "RUN_PYTORCH_TESTS",
            defaultValue: false,
            description: "Try building PYTORCH with latest CK develop branch (default: OFF)")
        string(
            name: 'ck_pytorch_branch',
            defaultValue: CURRENT_BRANCH_NAME,
            description: 'Specify which branch of CK to test with Pytorch (default: current branch)')
        booleanParam(
            name: "RUN_AITER_TESTS",
            defaultValue: false,
            description: "Run AITER tests with latest CK develop branch (default: OFF)")
        booleanParam(
            name: "RUN_FULL_CONV_TILE_TESTS",
            defaultValue: false,
            description: "Run CK Tile grouped convolution tests with latest CK develop branch (default: OFF)")
        string(
            name: 'aiter_branch',
            defaultValue: 'main',
            description: 'Specify which branch of AITER to use (default: main)')
        string(
            name: 'ck_aiter_branch',
            defaultValue: CURRENT_BRANCH_NAME,
            description: 'Specify which branch of CK to test with AITER (default: current branch)')
        booleanParam(
            name: "RUN_FA_TESTS",
            defaultValue: false,
            description: "Run Flash Attention tests with latest CK develop branch (default: OFF)")
        string(
            name: 'fa_base_docker',
            defaultValue: 'rocm/pytorch:rocm7.1.1_ubuntu24.04_py3.12_pytorch_release_2.9.1',
            description: 'Specify which base docker image to use for flash-attention tests')
        string(
            name: 'fa_branch',
            defaultValue: 'ck_improve_main',
            description: 'Specify which branch of flash-attention to use (default: ck_improve_main)')
        string(
            name: 'ck_fa_branch',
            defaultValue: CURRENT_BRANCH_NAME,
            description: 'Specify which branch of CK to test with flash-attention (default: current branch)')
        booleanParam(
            name: "RUN_FMHA_PYTHON_TESTS",
            defaultValue: false,
            description: "Manually run FMHA Python tests on a physical gfx1250 GPU (default: OFF)")
        booleanParam(
            name: "BUILD_FMHA_PYTHON",
            defaultValue: true,
            description: "Compile the FMHA Python bindings with a few kernels, without a GPU (default: ON)")
        booleanParam(
            name: "RUN_GDPA_PYTHON_TESTS",
            defaultValue: false,
            description: "Manually run GDPA Python tests on a physical gfx1250 GPU (default: OFF)")
        booleanParam(
            name: "BUILD_GDPA_PYTHON",
            defaultValue: true,
            description: "Compile the GDPA Python bindings with one kernel, without a GPU (default: ON)")
        string(
            name: 'fmha_python_base_docker',
            defaultValue: 'rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0',
            description: 'Specify which ROCm PyTorch image to use for FMHA and GDPA Python builds and tests')
        booleanParam(
            name: "RUN_DISPATCHER_CORRECTNESS_TESTS",
            defaultValue: false,
            description: "Run Correctness Tier for Dispatcher (default: OFF)")
        booleanParam(
            name: "RUN_DISPATCHER_PERF_TESTS",
            defaultValue: false,
            description: "Run Performance Tier for Dispatcher (default: OFF)")
        booleanParam(
            name: "FORCE_CI",
            defaultValue: false,
            description: "Force CI to run even when only non-relevant files are changed (default: OFF)")
        booleanParam(
            name: 'USE_CURRENT_BRANCH_FOR_CK_GROOVY',
            defaultValue: false,
            description: 'Load ck.groovy from the current branch instead of develop. Enable when testing pipeline changes (default: OFF).')
    }
    environment{
        dbuser = "${dbuser}"
        dbpassword = "${dbpassword}"
        dbsship = "${dbsship}"
        dbsshport = "${dbsshport}"
        dbsshuser = "${dbsshuser}"
        dbsshpassword = "${dbsshpassword}"
        gerrit_cred="${gerrit_cred}"
        DOCKER_BUILDKIT = "1"
    }
    stages{
        stage("Determine CI Execution") {
            agent none
            steps {
                script {
                    loadCk()
                    ck.runOnHealthyNode(rocmnode("nogpu")) {
                        showCompilerInfo(params.BUILD_DOCKER.toBoolean())
                        ck.checkoutComposableKernel()
                        // Runs here, not in "Static checks", so that it is not
                        // subject to the SHOULD_RUN_CI skip computed just below:
                        // a docs- or Markdown-only change skips CI but can still
                        // add a path that breaks the Windows checkout.
                        ck.runPathLengthCheck()
                        env.SHOULD_RUN_CI = String.valueOf(params.FORCE_CI.toBoolean() || params.RUN_FMHA_PYTHON_TESTS.toBoolean() || params.RUN_GDPA_PYTHON_TESTS.toBoolean() || ck.shouldRunCICheck())
                        echo "SHOULD_RUN_CI: ${env.SHOULD_RUN_CI}"
                        env.SHOULD_RUN_FMHA_PYTHON_TESTS = String.valueOf(params.RUN_FMHA_PYTHON_TESTS.toBoolean())
                        echo "SHOULD_RUN_FMHA_PYTHON_TESTS: ${env.SHOULD_RUN_FMHA_PYTHON_TESTS}"
                        env.SHOULD_RUN_GDPA_PYTHON_TESTS = String.valueOf(params.RUN_GDPA_PYTHON_TESTS.toBoolean())
                        echo "SHOULD_RUN_GDPA_PYTHON_TESTS: ${env.SHOULD_RUN_GDPA_PYTHON_TESTS}"
                        env.BUILD_GFX103 = String.valueOf(env.BRANCH_NAME == 'develop' || params.BUILD_GFX103.toBoolean())
                        echo "BUILD_GFX103: ${env.BUILD_GFX103}"
                        env.BUILD_GFX908 = String.valueOf(env.BRANCH_NAME == 'develop' || params.BUILD_GFX908.toBoolean())
                        echo "BUILD_GFX908: ${env.BUILD_GFX908}"
                    }
                }
            }
        }
        stage("Build Docker"){
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel{
                stage('Docker /opt/rocm'){
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("nogpu")) {
                                deleteDir()
                                ck.buildDocker('/opt/rocm')
                                if ("${env.COMPILER_INFO_DEFERRED}".toBoolean()) {
                                    showCompilerInfo(false, env.CK_BASE_IMAGE)
                                }
                                cleanWs()
                            }
                        }
                    }
                }
            }
        }
        stage("Static checks") {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            agent none
            steps{
                script {
                    loadCk()
                    ck.runOnHealthyNode(rocmnode("nogpu")) {
                        deleteDir()
                        ck.runStaticChecks()
                        cleanWs()
                    }
                }
            }
        }
        stage("Run Downstream Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel
            {
                stage("Run Pytorch Tests on gfx942")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_PYTORCH_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx942")) {
                                ck.run_downstream_tests(image: "${env.CK_PYTORCH_IMAGE}", timeoutHours: 2, execute_cmds: ck.getPytorchTestsCmds())
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Run AITER Tests on gfx942")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_AITER_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx942")) {
                                ck.run_downstream_tests(image: "${env.CK_AITER_IMAGE}", timeoutHours: 5, execute_cmds: ck.getAiterTestsCmds("gfx942"))
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Run AITER Tests on gfx950")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_AITER_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx950")) {
                                ck.run_downstream_tests(image: "${env.CK_AITER_IMAGE}", timeoutHours: 5, execute_cmds: ck.getAiterTestsCmds("gfx950"))
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Run FA Tests on gfx942")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_FA_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx942")) {
                                ck.run_downstream_tests(image: "${env.CK_FA_IMAGE}", timeoutHours: 5, execute_cmds: ck.getFaTestsCmds())
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Run FA Tests on gfx950")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_FA_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx950")) {
                                ck.run_downstream_tests(image: "${env.CK_FA_IMAGE}", timeoutHours: 5, execute_cmds: ck.getFaTestsCmds())
                                cleanWs()
                            }
                        }
                    }
                }
            }
        }
        stage("Run FMHA Python Tests on gfx1250")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_FMHA_PYTHON_TESTS.toBoolean() }
            }
            agent none
            steps{
                script {
                    loadCk()
                    ck.runOnHealthyNode(rocmnode("gfx1250")) {
                        ck.runFmhaPythonTests("gfx1250")
                        cleanWs()
                    }
                }
            }
        }
        stage("Run GDPA Python Tests on gfx1250")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_GDPA_PYTHON_TESTS.toBoolean() }
            }
            agent none
            steps{
                script {
                    loadCk()
                    ck.runOnHealthyNode(rocmnode("gfx1250")) {
                        ck.runGdpaPythonTests("gfx1250")
                        cleanWs()
                    }
                }
            }
        }
        stage("Run Full Grouped Conv Tile Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel
            {
                stage("Run Full Grouped Conv Tile Tests on gfx90a")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_FULL_CONV_TILE_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx90a")) {
                                deleteDir()
                                ck.runFullGroupedConvTileTests()
                                cleanWs()
                            }
                        }
                    }
                }
            }
        }
        stage("Run Grouped Conv Large Case Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel
            {
                stage("Run Grouped Conv Large Case Tests on gfx90a")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_GROUPED_CONV_LARGE_CASES_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx90a")) {
                                deleteDir()
                                ck.runGroupedConvLargeCaseTests()
                                cleanWs()
                            }
                        }
                    }
                }
            }
        }
        stage("Run Comprehensive Convolution Dataset Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel
            {
                stage("Run Comprehensive Dataset Tests on gfx90a")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_CONV_COMPREHENSIVE_DATASET.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx90a")) {
                                deleteDir()
                                ck.runComprehensiveConvDatasetTests()
                                cleanWs()
                            }
                        }
                    }
                }
            }
        }
        stage("Run DISPATCHER Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() && (params.RUN_DISPATCHER_CORRECTNESS_TESTS.toBoolean() || params.RUN_DISPATCHER_PERF_TESTS.toBoolean()) }
            }
            agent none
            steps {
                script {
                    loadCk()
                    // runDispatcherTests is defined in this branch's vars/ck.groovy.
                    // With USE_CURRENT_BRANCH_FOR_CK_GROOVY off (the default) loadCk()
                    // resolves to ck@develop instead, and any develop copy predating
                    // this change has no such method. Left unguarded that throws
                    // NoSuchMethodError and aborts the whole pipeline, taking stages
                    // with nothing to do with the dispatcher (FMHA, Build CK, Process
                    // results) down with it. Degrade to UNSTABLE so the rest of CI
                    // still reports and the operator gets an actionable message.
                    try {
                        ck.runDispatcherTests(
                            this.&rocmnode,
                            params.RUN_DISPATCHER_CORRECTNESS_TESTS.toBoolean(),
                            params.RUN_DISPATCHER_PERF_TESTS.toBoolean(),
                            params.BUILD_COMPILER)
                    } catch (NoSuchMethodError e) {
                        // Only swallow the missing-DSL-method case; a NoSuchMethodError
                        // raised from inside a working runDispatcherTests must still fail.
                        if (!"${e.message}".contains("runDispatcherTests")) {
                            throw e
                        }
                        echo "DISPATCHER tests SKIPPED: the loaded ck.groovy does not define " +
                             "runDispatcherTests. Re-run with USE_CURRENT_BRANCH_FOR_CK_GROOVY=true " +
                             "to load ck.groovy from this branch instead of develop."
                        currentBuild.result = 'UNSTABLE'
                    }
                }
            }
        }
        stage("Run CK_TILE_FMHA Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel
            {
                stage("Run CK_TILE_FMHA Tests on gfx90a")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_CK_TILE_FMHA_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx90a")) {
                                deleteDir()
                                ck.buildAndTest(setup_args: "NO_CK_BUILD", build_type: 'Release', execute_cmd: ck.build_and_run_fmha("gfx90a"))
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Run CK_TILE_FMHA Tests on gfx942")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_CK_TILE_FMHA_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx942")) {
                                deleteDir()
                                ck.buildAndTest(setup_args: "NO_CK_BUILD", build_type: 'Release', execute_cmd: ck.build_and_run_fmha("gfx942"))
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Run CK_TILE_FMHA Tests on gfx950")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_CK_TILE_FMHA_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx950")) {
                                deleteDir()
                                ck.buildAndTest(setup_args: "NO_CK_BUILD", build_type: 'Release', execute_cmd: ck.build_and_run_fmha("gfx950"))
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Run CK_TILE_FMHA Tests on gfx1201")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_CK_TILE_FMHA_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx1201")) {
                                deleteDir()
                                ck.buildAndTest(setup_args: "NO_CK_BUILD", build_type: 'Release', execute_cmd: ck.build_and_run_fmha("gfx1201"))
                                cleanWs()
                            }
                        }
                    }
                }
            }
        }
        stage("Run CK_TILE_GDPA Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel
            {
                stage("Run CK_TILE_GDPA Tests on gfx1250")
                {
                    when {
                        beforeAgent true
                        expression { params.RUN_CK_TILE_GDPA_TESTS.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx1250")) {
                                deleteDir()
                                ck.buildAndTest(setup_args: "NO_CK_BUILD", build_type: 'Release', execute_cmd: ck.build_and_run_gdpa("gfx1250"))
                                cleanWs()
                            }
                        }
                    }
                }
            }
        }

		stage("Build CK and run Tests")
        {
            when {
                beforeAgent true
                expression { env.SHOULD_RUN_CI.toBoolean() }
            }
            parallel
            {
                stage("Build CK and run Tests on gfx942")
                {
                    when {
                        beforeAgent true
                        expression { (params.BUILD_GFX942.toBoolean() || params.RUN_FULL_QA.toBoolean()) && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx942")) {
                                deleteDir()
                                ck.runBuildCKAndTests("gfx942")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build CK and run Tests on gfx950")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_GFX950.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx950")) {
                                deleteDir()
                                ck.runBuildCKAndTests("gfx950")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build CK and run Tests on gfx908")
                {
                    when {
                        beforeAgent true
                        expression { env.BUILD_GFX908.toBoolean() && !params.RUN_FULL_QA.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent{ label rocmnode("gfx908") }
                    steps{
                        deleteDir()
                        script { loadCk(); ck.runBuildCKAndTests("gfx908") }
                        cleanWs()
                    }
                }
                stage("Build CK and run Tests on gfx90a")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_GFX90A.toBoolean() && !params.RUN_FULL_QA.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx90a")) {
                                deleteDir()
                                ck.runBuildCKAndTests("gfx90a")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build CK instances for all supported targets")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_INSTANCES_ONLY.toBoolean() && !params.RUN_FULL_QA.toBoolean() }
                    }
                    agent none
                    environment{
                        setup_args = "NO_CK_BUILD"
                        execute_args = """ cmake -G Ninja -D CMAKE_PREFIX_PATH=/opt/rocm \
                                            -DCMAKE_CXX_COMPILER="${params.BUILD_COMPILER}" \
                                            -DCMAKE_HIP_COMPILER="${params.BUILD_COMPILER}" \
                                            -DGPU_ARCHS="gfx908;gfx90a;gfx942;gfx950;gfx10-3-generic;gfx11-generic;gfx11-7-generic;gfx12-generic;gfx1250;gfx1250-strict" \
                                            -D CMAKE_BUILD_TYPE=Release \
                                            -DHIPTENSOR_REQ_LIBS_ONLY=ON \
                                            -DMIOPEN_REQ_LIBS_ONLY=ON .. && ninja -j64 """
                    }
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx942")) {
                                deleteDir()
                                ck.runBuildInstancesOnly(params.BUILD_COMPILER)
                                cleanWs()
                            }
                        }
                    }
                }
                /*
                stage("Build CK and run Tests on gfx1010")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_GFX101.toBoolean() && !params.RUN_FULL_QA.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent{ label rocmnode("gfx1010") }
                    steps{
                        deleteDir()
                        script { loadCk(); ck.runBuildCKAndTests("gfx10-1-generic") }
                        cleanWs()
                    }
                }
                */
                stage("Build CK and run Tests on gfx1030")
                {
                    when {
                        beforeAgent true
                        expression { env.BUILD_GFX103.toBoolean() && !params.RUN_FULL_QA.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx1030")) {
                                deleteDir()
                                ck.runBuildCKAndTests("gfx10-3-generic")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build CK and run Tests on gfx11")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_GFX11.toBoolean() && !params.RUN_FULL_QA.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode('miopen && (gfx1101 || gfx1100)') {
                                deleteDir()
                                ck.runBuildCKAndTests("gfx11-generic")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build CK and run Tests on gfx1201")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_GFX12.toBoolean() && !params.RUN_FULL_QA.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx1201")) {
                                deleteDir()
                                ck.runBuildCKAndTests("gfx12-generic")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build CK for gfx1250")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_GFX1250.toBoolean() && !params.RUN_FULL_QA.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("gfx90a")) {
                                deleteDir()
                                ck.runBuildCKAndTests("gfx1250")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build FMHA Python API for gfx1250")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_FMHA_PYTHON.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("nogpu")) {
                                deleteDir()
                                runFmhaPythonBuildCheck("gfx1250")
                                cleanWs()
                            }
                        }
                    }
                }
                stage("Build GDPA Python API for gfx1250")
                {
                    when {
                        beforeAgent true
                        expression { params.BUILD_GDPA_PYTHON.toBoolean() && !params.BUILD_INSTANCES_ONLY.toBoolean() }
                    }
                    agent none
                    steps{
                        script {
                            loadCk()
                            ck.runOnHealthyNode(rocmnode("nogpu")) {
                                deleteDir()
                                runGdpaPythonBuildCheck("gfx1250")
                                cleanWs()
                            }
                        }
                    }
                }
            }
            post {
                always {
                    node(rocmnode("nogpu")) {
                        script {
                            loadCk()
                            // Simulate capture
                            ck.generateAndArchiveBuildTraceVisualization("ck_build_trace_gfx11.json")
                            ck.generateAndArchiveBuildTraceVisualization("ck_build_trace_gfx12.json")
                            ck.generateAndArchiveBuildTraceVisualization("ck_build_trace_gfx90a.json")
                            ck.generateAndArchiveBuildTraceVisualization("ck_build_trace_gfx942.json")
                            ck.generateAndArchiveBuildTraceVisualization("ck_build_trace_gfx950.json")
                        }
                        cleanWs()
                    }
                }
                success {
                    script {
                        node(rocmnode("nogpu")) {
                            loadCk()
                            // Report the parent stage build ck and run tests status
                            ck.setGithubStatus("${env.STAGE_NAME}", 'success', "Stage ${env.STAGE_NAME} passed")
                            echo "Reporting success status for build ck and run tests"
                        }
                    }
                }
            }
        }
        stage("Process Performance Test Results")
        {
            parallel
            {
                stage("Process results"){
                    when {
                        beforeAgent true
                        expression { (params.RUN_PERFORMANCE_TESTS.toBoolean() || params.BUILD_INSTANCES_ONLY.toBoolean() || params.RUN_CK_TILE_FMHA_TESTS.toBoolean()|| params.BUILD_PACKAGES.toBoolean()) }
                    }
                    agent { label 'mici' }
                    steps{
                        deleteDir()
                        script {
                            loadCk()
                            ck.process_results()
                        }
                        cleanWs()
                    }
                }
            }
            post {
                success {
                    script {
                        node(rocmnode("nogpu")) {
                            loadCk()
                            // Report the skipped parent's stage status
                            ck.setGithubStatus("${env.STAGE_NAME}", 'success', "Stage ${env.STAGE_NAME} passed")
                            echo "Process Performance Test Results stage skipped."
                        }
                    }
                }
            }
        }
    }
    post {
        success {
            script {
                node(rocmnode("nogpu")) {
                    loadCk()
                    ck.setGithubStatus('Math CI Summary', 'success', "Math CI passed")
                }
            }
        }
        failure {
            script {
                node(rocmnode("nogpu")) {
                    loadCk()
                    ck.setGithubStatus('Math CI Summary', 'failure', "Math CI failed")
                    ck.checkoutComposableKernel()
                    withCredentials([string(credentialsId: 'ck_ci_errors_webhook_url', variable: 'WEBHOOK_URL')]) {
                        sh 'bash projects/composablekernel/script/infra_helper/send_failure_notifications.sh'
                    }
                }
            }
        }
    }
}
