@NonCPS
String getGitHubCommitHash(def build)
{
    def scmAction = build?.actions.find { action ->
        action instanceof jenkins.scm.api.SCMRevisionAction
    }
    if (scmAction?.revision instanceof org.jenkinsci.plugins.github_branch_source.PullRequestSCMRevision)
    {
        return scmAction.revision.pullHash
    }
    else if (scmAction?.revision instanceof jenkins.plugins.git.AbstractGitSCMSource$SCMRevisionImpl)
    {
        return scmAction.revision.hash
    }
    return null
}

def show_node_info() {
    sh """
        echo "NODE_NAME = \$NODE_NAME"
        hostname
        lsb_release -sd
        uname -r
        cat /sys/module/amdgpu/version 2>/dev/null || echo "amdgpu driver: not loaded"
        ls /opt/ -la
    """
}

def setGithubStatus(String context, String state, String description) {
    def sha = env.GIT_COMMIT
    def targetUrl = env.RUN_DISPLAY_URL ?: env.BUILD_URL
    def statusUrl = "https://api.github.com/repos/ROCm/rocm-libraries/statuses/${sha}"
    withCredentials([usernamePassword(credentialsId: 'github-app-miopen', usernameVariable: 'GITHUB_APP', passwordVariable: 'GITHUB_TOKEN')]) {
        def code = '0'
        try {
            retry(3) {
                code = sh(returnStdout: true, script: """
                    curl -s -w "%{http_code}" -o /dev/null -X POST '${statusUrl}' \\
                        -H "Authorization: token \$GITHUB_TOKEN" \\
                        -H 'Content-Type: application/json' \\
                        -d '{"state":"${state}","context":"${context}","description":"${description}","target_url":"${targetUrl}"}'
                """).trim()
                if (!code.startsWith('2')) {
                    error("GitHub status POST returned ${code}")
                }
            }
        } catch (Exception e) {
            echo "WARNING: GitHub status POST failed after retries (context=${context}, state=${state}, code=${code})"
        }
    }
}

// Retry a flaky git network operation a few times with backoff. Handles
// momentary DNS/connectivity blips (e.g. "Could not resolve host: github.com")
// that would otherwise fail the whole build. Wrap each network-touching git
// step (ref-repo clone/update, SCM checkout) so a transient blip retries
// instead of failing the build. If all attempts fail, the node likely can't
// reach github at all, so escalate to a NodeFault: runOnHealthyNode then
// excludes this node and reruns the stage on another one.
def gitNetRetry(String label, Closure body) {
    int maxAttempts = 3
    for (int i = 1; i <= maxAttempts; i++) {
        try { body(); return }
        catch (e) {
            if (i == maxAttempts) {
                echo "${label} failed all ${maxAttempts} attempts on ${env.NODE_NAME}; treating as node fault to reroute to another node: ${e.message}"
                throw new org.ck.NodeFault("${label}: ${e.message}")
            }
            echo "${label} failed (attempt ${i}/${maxAttempts}) on ${env.NODE_NAME}, retrying in 15s: ${e.message}"
            sleep(time: 15, unit: 'SECONDS')
        }
    }
}

def cloneUpdateRefRepo() {
    def refRepoPath = "/var/jenkins/ref-repo/rocm-libraries"
    // The mirror lives on the machine's filesystem, so the lock has to be keyed on the machine.
    // NODE_NAME is per Jenkins agent, and several agents can now share one machine, which would
    // let them clone/fetch into the same mirror concurrently.
    // MIOpen shares this mirror and locks on the same label, so the two must be kept identical.
    def hostId = sh(script: 'hostname', returnStdout: true).trim()
    def lockLabel = "git ref repo lock - ${hostId}"
    def folderExists = sh(
        script: "test -d ${refRepoPath}/refs",
        returnStatus: true
    ) == 0

    if (!folderExists) {
        echo "rocm-libraries repo does not exist at ${refRepoPath}, creating mirror clone..."
        echo "locking on label: ${lockLabel}"
        lock(lockLabel) {
            def cloneCommand = """
                set -ex
                rm -rf ${refRepoPath} && mkdir -p ${refRepoPath}
                git clone --mirror https://github.com/ROCm/rocm-libraries.git ${refRepoPath}
            """
            gitNetRetry("clone ref repo") { sh(script: cloneCommand, label: "clone ref repo") }
        }
        echo "Completed git clone, lock released"
    }
    echo "rocm-libraries repo exists at ${refRepoPath}, performing git remote update..."
    echo "locking on label: ${lockLabel}"
    lock(lockLabel) {
        def fetchCommand = """
            set -ex
            cd ${refRepoPath}
            git remote prune origin
            git remote update
        """
        gitNetRetry("update ref repo") { sh(script: fetchCommand, label: "update ref repo") }
    }
    echo "Completed git ref repo fetch, lock released"
}

def checkoutComposableKernel()
{
    //update ref repo
    cloneUpdateRefRepo()
    // checkout project
    gitNetRetry("checkout scm") { checkout scm }
    // getGitHubCommitHash reads SCMRevisionAction recorded before any local merge,
    // giving the true PR branch tip (pullHash) or branch HEAD (hash).
    // Falls back to ORIG_HEAD (pre-merge HEAD set by git merge) when SCMRevisionAction
    // is unavailable, then to HEAD for branch builds where no merge occurred.
    env.GIT_COMMIT = getGitHubCommitHash(currentBuild.rawBuild) ?: sh(returnStdout: true, script: '''
        git rev-parse ORIG_HEAD 2>/dev/null || git rev-parse HEAD
    ''').trim()
}

def generateAndArchiveBuildTraceVisualization(String buildTraceFileName) {
    try {
        checkoutComposableKernel()

        // Retrieve the build trace artifact
        def traceFileExists = false
        try {
            copyArtifacts(
                projectName: env.JOB_NAME,
                selector: specific(env.BUILD_NUMBER),
                filter: buildTraceFileName
            )
            traceFileExists = fileExists(buildTraceFileName)
        } catch (Exception e) {
            echo "Could not copy build trace artifact: ${e.getMessage()}"
            traceFileExists = false
            return
        }
        
        sh """
            echo "post artifact download:"
            ls -la
        """
        
        // Pull image
        def image = "ghcr.io/puppeteer/puppeteer:24.30.0"
        echo "Pulling image: ${image}"
        def retimage = docker.image("${image}")
        retimage.pull()

        // Create a temporary workspace
        sh """#!/bin/bash
            ls -la
            mkdir -p workspace
            cp ./projects/composablekernel/script/infra_helper/capture_build_trace.js ./workspace
            cp ${buildTraceFileName} ./workspace/${buildTraceFileName}
            chmod 777 ./workspace
            ls -la ./workspace
        """

        // Run container to get snapshot
        def dockerOpts = "--cap-add=SYS_ADMIN -v \"\$(pwd)/workspace:/workspace\" -e NODE_PATH=/home/pptruser/node_modules -e BUILD_TRACE_FILE=${buildTraceFileName}"
        // Create unique image name by sanitizing job name
        def sanitizedJobName = env.JOB_NAME.replaceAll(/[\/\\:*?"<>| ]/, '_').replaceAll('%2F', '_')
        def architectureName = (buildTraceFileName =~ /(gfx[0-9a-zA-Z]+)/)[0][1]
        def imageName = "perfetto_snapshot_${sanitizedJobName}_build_${env.BUILD_NUMBER}_${architectureName}.png"
        sh """
            docker run --rm ${dockerOpts} ${image} node /workspace/capture_build_trace.js
            mv ./workspace/perfetto_snapshot_build.png ./workspace/${imageName}
        """
        
        // Archive the snapshot
        sh """
            mv ./workspace/${imageName} ${imageName}
        """
        archiveArtifacts "${imageName}"

        // Notify the channel
        withCredentials([string(credentialsId: 'ck_ci_build_perf_webhook_url', variable: 'WEBHOOK_URL')]) {
        sh '''
            # Create build trace filename with build number based on the original filename
            BUILD_TRACE_WITH_NUMBER=$(echo "''' + buildTraceFileName + '''" | sed 's/.json/_''' + sanitizedJobName + '''_''' + env.BUILD_NUMBER + '''_''' + architectureName + '''.json/')
            
            # Convert image to base64
            echo "Converting image to base64..."
            IMAGE_BASE64=$(base64 -w 0 ''' + imageName + ''')
            echo "Image base64 length: ${#IMAGE_BASE64}"
            
            # Convert build trace to base64
            echo "Converting build trace to base64..."
            BUILD_TRACE_BASE64=$(base64 -w 0 ''' + buildTraceFileName + ''')
            echo "Build trace base64 length: ${#BUILD_TRACE_BASE64}"
            
            # Create JSON payload with base64 data
            echo "Creating JSON payload..."
            {
                printf '{\n'
                printf '    "jobName": "%s",\n' "''' + env.JOB_NAME + '''"
                printf '    "buildNumber": "%s",\n' "''' + env.BUILD_NUMBER + '''"
                printf '    "jobUrl": "%s",\n' "''' + env.RUN_DISPLAY_URL + '''"
                printf '    "imageName": "%s",\n' "''' + imageName + '''"
                printf '    "architecture": "%s",\n' "''' + architectureName + '''"
                printf '    "imageData": "%s",\n' "$IMAGE_BASE64"
                printf '    "buildTraceName": "%s",\n' "$BUILD_TRACE_WITH_NUMBER"
                printf '    "buildTraceData": "%s"\n' "$BUILD_TRACE_BASE64"
                printf '}\n'
            } > webhook_payload.json
            
            echo "JSON payload created, size: $(wc -c < webhook_payload.json) bytes"
            
            curl -X POST "${WEBHOOK_URL}" \
            -H "Content-Type: application/json" \
            -d @webhook_payload.json
            
            # Clean up temporary file
            rm -f webhook_payload.json
        '''
        }
    } catch (Exception e) {
        echo "Throwing error exception while generating build trace visualization"
        echo 'Exception occurred: ' + e.toString()
    }
}

def nthreads() {
    def nproc = sh(returnStdout: true, script: 'nproc')
    echo "Number of cores: ${nproc}"
    def n = nproc.toInteger()
    if (n > 64){
        n = 64
    }
    echo "Number of threads used for building: ${n}"
    return n
}

def runShell(String command){
    def responseCode = sh returnStatus: true, script: "${command} > tmp.txt"
    def output = readFile(file: "tmp.txt")
    return (output != "")
}

// Path-length check (ROCM-29381). Bounds the repository-relative path so the
// absolute path stays under the Windows MAX_PATH of 260; ninja's Stat() does
// not honour LongPathsEnabled, so an over-long source path fails the build.
//
// Scoped to the files this change adds or renames (--diff-filter=AR) rather
// than the whole tree: the tree already carries paths over the limit, and
// unrelated work must not be blocked by them. New paths are what we need to
// keep short. Modifications are excluded on purpose, so a PR that merely
// edits a pre-existing long file is not forced into a rename project.
// Deletions are excluded too, so removing a long path always passes.
//
// The diff itself lives in check_changed_path_length.sh, not inline here: a
// `git diff ... | xargs` pipeline returns xargs's status, so a base ref that
// does not resolve produced no files and still reported success. The script
// resolves the base explicitly and fails loudly when it cannot.
//
// Called from the unconditional "Determine CI Execution" stage rather than from
// runStaticChecks(), because that stage is gated on SHOULD_RUN_CI and a change
// touching only docs, Markdown, .github or .gitignore skips it -- yet such a
// change can still add a path that breaks the Windows checkout. The script needs
// only bash and git, so it runs directly on the node instead of inside the CK
// docker image, and does not depend on the "Build Docker" stage having run.
//
// The base branch is interpolated by Groovy rather than read from the shell's
// environment, so the check does not depend on CHANGE_TARGET being exported.
def runPathLengthCheck() {
    def baseBranch = env.CHANGE_TARGET ?: "develop"
    dir("projects/composablekernel") {
        sh "script/check_changed_path_length.sh ${baseBranch}"
    }
}

def shouldRunCICheck() {
    // File patterns that should not trigger CI
    def skipFilePatterns = [
        /^projects\/composablekernel\/\.github\/.*/, // GitHub workflow files
        /^projects\/composablekernel\/docs\/.*/, // Documentation files
        /^projects\/composablekernel\/LICENSE$/, // License file
        /^projects\/composablekernel\/.*\.gitignore$/, // Git ignore files
        /^projects\/composablekernel\/.*\.md$/ // Markdown files
    ]
    
    try {
        // Always run if this is a base branch build
        def baseBranch = "develop"
        def isBaseBranchBuild = (env.CHANGE_ID == null && env.BRANCH_NAME == baseBranch)

        if (isBaseBranchBuild) {
            echo "Base branch (${baseBranch}) build detected - always running CI for safety"
            return true
        }

        // Get the list of changed files (all files touched in any commit, even if reverted)
        def changedFiles = sh(
            returnStdout: true,
            script: '''
                BASE_BRANCH="develop"

                if [ "$CHANGE_ID" != "" ]; then
                    # For PR builds, get all files touched in any commit
                    echo "PR build detected, checking all touched files against origin/$CHANGE_TARGET" >&2
                    git log --name-only --pretty=format: origin/$CHANGE_TARGET..HEAD -- projects/composablekernel/ | sort -u | grep -v '^$' || true
                else
                    # For feature branch builds, compare against merge-base with base branch
                    MERGE_BASE=$(git merge-base HEAD origin/$BASE_BRANCH 2>/dev/null || echo "HEAD~1")
                    echo "Branch build detected, checking all touched files since merge-base: $MERGE_BASE" >&2
                    git log --name-only --pretty=format: $MERGE_BASE..HEAD -- projects/composablekernel/ | sort -u | grep -v '^$' || true
                fi
            '''
        ).trim().split('\n')
        
        if (changedFiles.size() == 1 && changedFiles[0] == '') {
            echo "No changed files detected - this might be a manual trigger or merge commit, running CI for safety"
            return true
        }
        
        echo "Changed files: ${changedFiles.join(', ')}"
        
        // Separate files into those requiring CI and those that can be skipped
        def filesRequiringCI = []
        def skippedFiles = []

        changedFiles.each { file ->
            def shouldSkip = skipFilePatterns.any { pattern ->
                file ==~ pattern
            }

            if (shouldSkip) {
                skippedFiles.add(file)
            } else {
                filesRequiringCI.add(file)
            }
        }

        // Debug output
        if (skippedFiles.size() > 0) {
            echo "Files that don't require CI (${skippedFiles.size()}):"
            skippedFiles.each { echo "  - ${it}" }
        }

        if (filesRequiringCI.size() > 0) {
            echo "Files that require CI (${filesRequiringCI.size()}):"
            filesRequiringCI.each { echo "  - ${it}" }
            return true
        } else {
            echo "Only non-relevant files changed, skipping CI"
            return false
        }
    } catch (Exception e) {
        echo "Error checking changed files: ${e.getMessage()}, running CI by default"
        return true
    }
}

def getBaseDockerImageName(){
    def img
    if (params.USE_CUSTOM_DOCKER != ""){
        img = "${params.USE_CUSTOM_DOCKER}"
    }
    else{
        img = "${env.CK_DOCKERHUB}:ck_ub24.04_rocm${params.ROCMVERSION}"
        }
    return img
}

def getDockerImageName(){
    def img
    def base_name = getBaseDockerImageName()
    if (params.USE_CUSTOM_DOCKER != ""){
        img = "${params.USE_CUSTOM_DOCKER}"
    }
    else{
       if (params.COMPILER_VERSION == "") {
           img = "${base_name}"
       }
       else{
          if (params.COMPILER_COMMIT == ""){
             img = "${base_name}_${params.COMPILER_VERSION}"
          }
          else{
             def commit = "${params.COMPILER_COMMIT}"[0..6]
             img = "${base_name}_${params.COMPILER_VERSION}_${commit}"
          }
       }
    }
    return img
}

def check_host() {
    if ("${env.CK_SCCACHE}" != "null"){
        def SCCACHE_SERVER="${env.CK_SCCACHE.split(':')[0]}"
        echo "sccache server: ${SCCACHE_SERVER}"
        sh "chmod +w -R ${env.WORKSPACE}"
        sh '''ping -c 1 -p 6379 "${SCCACHE_SERVER}" | echo $? > tmp.txt'''
        def output = readFile(file: "tmp.txt")
        echo "tmp.txt contents: \$output"
        return (output != "0")
    }
    else{
        return 1
    }
}

def check_arch_name(){
    sh 'rocminfo | tee rocminfo.log'
    if ( runShell('grep -n "gfx90a" rocminfo.log') ){
        return "gfx90a"
    }
    else if ( runShell('grep -n "gfx942" rocminfo.log') ) {
        return "gfx942"
    }
    else if ( runShell('grep -n "gfx101" rocminfo.log') ) {
        return "gfx101"
    }
    else if ( runShell('grep -n "gfx103" rocminfo.log') ) {
        return "gfx103"
    }
    else if ( runShell('grep -n "gfx11" rocminfo.log') ) {
        return "gfx11"
    }
    else if ( runShell('grep -n "gfx120" rocminfo.log') ) {
        return "gfx12"
    }
    else if ( runShell('grep -n "gfx908" rocminfo.log') ) {
        return "gfx908"
    }
    else if ( runShell('grep -n "gfx950" rocminfo.log') ) {
        return "gfx950"
    }
    else {
        return ""
    }
}

// Kept for backward compatibility with open PRs that call this via ck.groovy
// wrappers. New code should use pullImage(), which classifies failures as
// NodeFault/TransientFault instead of collapsing them to "Unable to locate image".
def getDockerImage(Map conf=[:]){
    def image
    if ( conf.get("docker_name", "") != "" ){
        image = conf.get("docker_name", "")
        echo "Using special docker: ${image}"
    }
    else{
        image = getDockerImageName()
        echo "Using default docker: ${image}"
    }
    //Check if image exists
    def retimage
    try
    {
        echo "Pulling image: ${image}"
        retimage = docker.image("${image}")
        withDockerRegistry([ credentialsId: "ck_docker_cred", url: "" ]) {
            retimage.pull()
        }
    }
    catch(Exception ex)
    {
        error "Unable to locate image: ${image}"
    }
    return [retimage, image]
}

// ---------------------------------------------------------------------------
// Node-health retry. See docs/node_health_ci_resilience.md
// ---------------------------------------------------------------------------

// Cheap host-level probes — exit status is the answer, no log parsing.
def daemonUp() {
    echo "Preflight: checking docker daemon"
    sh(returnStatus:true, script:'docker info >/dev/null 2>&1') == 0
}
def driverUp() {
    echo "Preflight: checking amdgpu driver"
    sh(returnStatus:true, script:'test -e /sys/module/amdgpu/version') == 0
}
def devicesUp() {
    echo "Preflight: checking GPU devices"
    sh(returnStatus:true, script:'test -e /dev/kfd && ls /dev/dri/renderD* >/dev/null 2>&1') == 0
}
def cacheWritable() { sh(returnStatus:true, script:'D=${SCCACHE_DIR:-/.cache/sccache}; mkdir -p "$D/probe" 2>/dev/null') == 0 }
def diskOk(String path='/var/jenkins', int minGb=5) {
    echo "Preflight: checking disk space on ${path} (minimum ${minGb}GB)"
    if (sh(returnStatus:true, script:"test -d ${path}") != 0) {
        echo "Preflight: disk check path ${path} does not exist, skipping"
        return true
    }
    sh(returnStdout:true, script:"df --output=avail -BG ${path} | tail -1 | tr -dc '0-9'").trim().toInteger() >= minGb
}

// In-container probe: image must already be pulled and authenticated before calling.
def gpuUsable(String image) { sh(returnStatus:true, script:"docker run --rm --device=/dev/kfd --device=/dev/dri ${image} rocminfo 2>/dev/null | grep -q gfx") == 0 }

// Fail fast with a NodeFault if this agent is unfit to build. Host-only — no image
// required. Image/registry/container faults are classified in the body by pullImage
// and the in-container GPU check, where the correct conf is available.
def preflight(boolean requireGpu) {
    echo "Preflight: starting node health checks on ${env.NODE_NAME}"
    if (!daemonUp())  throw new org.ck.NodeFault('docker-daemon-down')
    if (requireGpu) {
        if (!driverUp())  throw new org.ck.NodeFault('driver-not-loaded')
        if (!devicesUp()) throw new org.ck.NodeFault('gpu-devices-missing')
    }
    if (!diskOk())    throw new org.ck.NodeFault('disk-space-low')
    echo "Preflight: all checks passed on ${env.NODE_NAME}"
    // sccache cache-dir writability is not checked here: sccache runs inside
    // the container, so /.cache/sccache on the host is always root-owned and
    // a host-level mkdir probe would always fail (false NodeFault on every node).
}

// Like getDockerImage but classifies failures: dead daemon -> NodeFault,
// missing image -> config error (no retry), any other pull failure -> TransientFault.
// Preserves getDockerImage's credentials, plugin pull, and [retimage, image] return.
def pullImage(Map conf=[:]) {
    def image = conf.get("docker_name", "") ?: getDockerImageName()
    echo "Pulling image: ${image}"

    if (!daemonUp()) throw new org.ck.NodeFault('docker-daemon-down')

    def retimage = docker.image("${image}")
    try {
        withDockerRegistry([ credentialsId: "ck_docker_cred", url: "" ]) {
            retimage.pull()
        }
    }
    catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e) {
        throw e                                                          // abort — never reclassify
    }
    catch (Exception e) {
        if (!daemonUp()) throw new org.ck.NodeFault('docker-daemon-down')  // daemon died mid-pull
        def exists
        withDockerRegistry([ credentialsId: "ck_docker_cred", url: "" ]) {
            exists = sh(returnStatus:true, script:"docker manifest inspect --insecure ${image} >/dev/null 2>&1") == 0
        }
        if (!exists) error("image not found: ${image}")                 // config error: no retry
        throw new org.ck.TransientFault('registry-pull')                // image exists, pull failed: glitch
    }
    return [retimage, image]
}

// Build a label expression that excludes already-tried nodes.
def exclude(String label, List nodes) {
    if (!nodes) return label
    return "(${label}) && " + nodes.collect { "!${it}" }.join(" && ")
}

// Retry body on the SAME node for TransientFault only. NodeFault and anything
// untyped propagate immediately so the outer loop can move to a different node.
def runInPlace(Closure body, int maxAttempts) {
    int attempt = 0
    while (true) {
        try { body(); return }
        catch (org.ck.TransientFault e) {
            attempt++
            if (attempt < maxAttempts) {
                echo "transient fault, retry ${attempt}/${maxAttempts}: ${e.message}"
                continue
            }
            throw e
        }
    }
}

// Allocate a healthy node, preflight it, run body. NodeFaults (or glitches that
// outlast in-place retries) reroute to a different node. Aborts and real build
// failures propagate without retry.
def runOnHealthyNode(String label, Closure body) {
    int transientRetries = 2   // glitch retries on the SAME node before moving on
    int nodeAttempts     = 3   // how many DIFFERENT nodes to try before giving up

    def excluded = []
    for (int attempt = 0; attempt < nodeAttempts; attempt++) {
        def attemptNode = null
        try {
            node(exclude(label, excluded)) {
                attemptNode = env.NODE_NAME
                echo "Node attempt ${attempt + 1}/${nodeAttempts} on ${attemptNode}"
                // Derive GPU requirement from the node label: only "nogpu" stages
                // skip the driver/device checks. A new non-GPU label would need
                // adding here (otherwise preflight would wrongly demand a GPU).
                preflight(!label.contains('nogpu'))
                runInPlace(body, transientRetries)
            }
            return
        }
        catch (org.ck.NodeFault e)      { echo "Node attempt ${attempt + 1}/${nodeAttempts} failed (node fault on ${attemptNode}): ${e.message}";               excluded << attemptNode }
        catch (org.ck.TransientFault e) { echo "Node attempt ${attempt + 1}/${nodeAttempts} failed (glitch outlasted retries on ${attemptNode}): ${e.message}"; excluded << attemptNode }
        // FlowInterruptedException (abort) and real build errors: propagate, no retry.
        // buildAndTest sets failure status for real failures; abort needs no status update.
    }
    error("exhausted ${nodeAttempts} nodes: ${excluded.join(', ')}")
}

// Build and push a docker image, capturing its digest into the specified env var.
// If forceBuild is false, will skip building if the image already exists in the registry.
def buildAndPushDockerImage(String install_prefix, String image_name, String dockerExtraArgs, boolean forceBuild){
    show_node_info()
    env.DOCKER_BUILDKIT=1
    checkoutComposableKernel()
    def dockerArgs = "--build-arg PREFIX=${install_prefix} --build-arg compiler_version='${params.COMPILER_VERSION}' --build-arg compiler_commit='${params.COMPILER_COMMIT}' --build-arg ROCMVERSION='${params.ROCMVERSION}' "
    dockerArgs += " " + dockerExtraArgs

    if(!forceBuild){
        try{
            echo "Checking for image: ${image_name}"
            withDockerRegistry([ credentialsId: "ck_docker_cred", url: "" ]) {
                sh "docker manifest inspect --insecure ${image_name}"
            }
            echo "Image: ${image_name} found! Skipping building image"
            return image_name
        }
        catch(Exception ex){
            echo "Unable to locate image: ${image_name}. Will attempt to build image now."
        }
    }

    echo "Building image: ${image_name} with args: ${dockerArgs}"
    def retimage = docker.build("${image_name}", dockerArgs)
    withDockerRegistry([ credentialsId: "ck_docker_cred", url: "" ]) {
        retimage.push()
    }
    def digest = sh(returnStdout: true, script: "docker inspect --format='{{index .RepoDigests 0}}' ${image_name}").trim()
    echo "Built image digest: ${digest}"
    echo "Pruning dangling Docker images to free disk space on CI agent"
    sh "docker image prune -f --filter 'dangling=true' || true"
    return digest
}

def buildDockerBase(install_prefix){
    def image_name = getDockerImageName()
    def base_image_name = getBaseDockerImageName()
    echo "Building Docker for ${image_name}"
    def dockerExtraArgs = " -f projects/composablekernel/Dockerfile . "
    if(params.COMPILER_VERSION == "develop" || params.COMPILER_VERSION == "amd-staging" || params.COMPILER_COMMIT != ""){
        dockerExtraArgs = " --no-cache --build-arg BASE_DOCKER='${base_image_name}' -f projects/composablekernel/Dockerfile.compiler . "
    }
    else if(params.COMPILER_VERSION == "therock"){
        dockerExtraArgs = " --no-cache -f projects/composablekernel/Dockerfile . "
    }
    env.CK_BASE_IMAGE = buildAndPushDockerImage(install_prefix, image_name, dockerExtraArgs, params.BUILD_DOCKER.toBoolean())
}

def buildDockerPytorch(install_prefix){
    def image_name = "${env.CK_DOCKERHUB_PRIVATE}:ck_pytorch"
    def dockerExtraArgs = " --no-cache -f projects/composablekernel/Dockerfile.pytorch --build-arg CK_PYTORCH_BRANCH='${params.ck_pytorch_branch}' . "
    env.CK_PYTORCH_IMAGE = buildAndPushDockerImage(install_prefix, image_name, dockerExtraArgs, true)
}

def buildDockerAiter(install_prefix){
    def image_name = "${env.CK_DOCKERHUB_PRIVATE}:ck_aiter"
    def dockerExtraArgs = " --no-cache -f projects/composablekernel/Dockerfile.aiter --build-arg AITER_BRANCH='${params.aiter_branch}' --build-arg CK_AITER_BRANCH='${params.ck_aiter_branch}' . "
    env.CK_AITER_IMAGE = buildAndPushDockerImage(install_prefix, image_name, dockerExtraArgs, true)
}

def buildDockerFa(install_prefix){
    def image_name = "${env.CK_DOCKERHUB_PRIVATE}:ck_fa"
    def dockerExtraArgs = " --no-cache -f projects/composablekernel/Dockerfile.fa"
    dockerExtraArgs += " --build-arg BASE_DOCKER='${params.fa_base_docker}'"
    dockerExtraArgs += " --build-arg FA_BRANCH='${params.fa_branch}'"
    dockerExtraArgs += " --build-arg CK_FA_BRANCH='${params.ck_fa_branch}'"
    dockerExtraArgs += " --build-arg GPU_ARCHS='gfx942;gfx950'"
    dockerExtraArgs += " . "
    env.CK_FA_IMAGE = buildAndPushDockerImage(install_prefix, image_name, dockerExtraArgs, true)
}

def buildDockerFmhaPython(install_prefix){
    def image_name = "${env.CK_DOCKERHUB_PRIVATE}:ck_fmha_python_${env.GIT_COMMIT.take(12)}_${env.BUILD_NUMBER}"
    def dockerExtraArgs = " -f projects/composablekernel/Dockerfile.fmha_python"
    dockerExtraArgs += " --build-arg BASE_DOCKER='${params.fmha_python_base_docker}'"
    dockerExtraArgs += " --build-arg GPU_ARCHS='gfx1250'"
    dockerExtraArgs += " --build-arg MAX_JOBS='${nthreads()}' . "
    env.CK_FMHA_PYTHON_IMAGE = buildAndPushDockerImage(install_prefix, image_name, dockerExtraArgs, true)
}

def buildDockerGdpaPython(install_prefix){
    def image_name = "${env.CK_DOCKERHUB_PRIVATE}:ck_gdpa_python_${env.GIT_COMMIT.take(12)}_${env.BUILD_NUMBER}"
    def dockerExtraArgs = " -f projects/composablekernel/Dockerfile.gdpa_python"
    dockerExtraArgs += " --build-arg BASE_DOCKER='${params.fmha_python_base_docker}'"
    dockerExtraArgs += " --build-arg GPU_ARCHS='gfx1250'"
    dockerExtraArgs += " --build-arg MAX_JOBS='${nthreads()}' . "
    env.CK_GDPA_PYTHON_IMAGE = buildAndPushDockerImage(install_prefix, image_name, dockerExtraArgs, true)
}

def buildDocker(install_prefix){
    buildDockerBase(install_prefix)
    if (params.RUN_PYTORCH_TESTS.toBoolean()) {
        buildDockerPytorch(install_prefix)
    }
    if (params.RUN_AITER_TESTS.toBoolean()) {
        buildDockerAiter(install_prefix)
    }
    if (params.RUN_FA_TESTS.toBoolean()) {
        buildDockerFa(install_prefix)
    }
    if (env.SHOULD_RUN_FMHA_PYTHON_TESTS.toBoolean()) {
        buildDockerFmhaPython(install_prefix)
    }
    if (env.SHOULD_RUN_GDPA_PYTHON_TESTS?.toBoolean()) {
        buildDockerGdpaPython(install_prefix)
    }
}

def get_docker_options(){
    def dockerOpts
    // Deliberately no --network=host: the container-local listeners we start (stunnel on
    // 127.0.0.1:6379 and the sccache server on 4226) would land in the host netns and
    // collide when several jobs share a node. Bridge networking gives each job its own
    // loopback, and everything we talk to (redis/sccache, registries, github) is outbound.
    if ( params.BUILD_INSTANCES_ONLY ){
        dockerOpts = "--group-add video --group-add render --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --env HIP_PLATFORM=amd "
    }
    else{ //only add kfd and dri paths if you actually going to run somthing on GPUs
        dockerOpts = "--device=/dev/kfd --device=/dev/dri --group-add video --group-add render --cap-add=SYS_PTRACE --security-opt seccomp=unconfined"
    }
    // on some machines the group ids for video and render groups may not be the same as in the docker image!
    def video_id = sh(returnStdout: true, script: 'getent group video | cut -d: -f3')
    def render_id = sh(returnStdout: true, script: 'getent group render | cut -d: -f3')
    dockerOpts = dockerOpts + " --group-add=${video_id} --group-add=${render_id} -v /var/jenkins/ref-repo/:/var/jenkins/ref-repo/ "
    echo "Docker flags: ${dockerOpts}"
    return dockerOpts
}

def build_client_examples(String arch){
    def cmd = """ cd ../client_example && rm -rf build && mkdir build && cd build && \
                cmake -DCMAKE_PREFIX_PATH="${env.WORKSPACE}/projects/composablekernel/install;/opt/rocm" \
                -DGPU_TARGETS="${arch}" \
                -DCMAKE_CXX_COMPILER="${params.BUILD_COMPILER}" \
                -DCMAKE_HIP_COMPILER="${params.BUILD_COMPILER}" \
                -DCMAKE_CXX_FLAGS=" -O3 " .. && make -j """
    return cmd
}

def build_and_run_fmha(String arch){
    def cmd = """ cmake -G Ninja -DCMAKE_PREFIX_PATH="${env.WORKSPACE}/projects/composablekernel/install;/opt/rocm" \
                -DGPU_TARGETS="${arch}" \
                -DCMAKE_CXX_COMPILER="${params.BUILD_COMPILER}" \
                -DCMAKE_HIP_COMPILER="${params.BUILD_COMPILER}" .. && \
                ninja -j128 tile_example_fmha_fwd tile_example_fmha_bwd && \
                cd ../ &&
                example/ck_tile/01_fmha/script/run_full_test.sh "CI_${params.COMPILER_VERSION}" "${env.BRANCH_NAME}" "${NODE_NAME}" "${arch}" """
    return cmd
}

// The example's smoke test, then test_ck_tile_gdpa_fwd (the same instances, built once): the
// gtest is a regression test, which no other stage runs on gfx1250.
def build_and_run_gdpa(String arch){
    def cmd = """ cmake -G Ninja -DCMAKE_PREFIX_PATH="${env.WORKSPACE}/projects/composablekernel/install;/opt/rocm" \
                -DGPU_TARGETS="${arch}" \
                -DCMAKE_CXX_COMPILER="${params.BUILD_COMPILER}" \
                -DCMAKE_HIP_COMPILER="${params.BUILD_COMPILER}" .. && \
                ninja -j128 tile_example_gdpa_fwd test_ck_tile_gdpa_fwd && \
                cd ../ &&
                example/ck_tile/58_gdpa/script/run_full_test.sh "CI_${params.COMPILER_VERSION}" "${env.BRANCH_NAME}" "${NODE_NAME}" "${arch}" """
    return cmd
}

def cmake_build(Map conf=[:]){

    def config_targets = conf.get("config_targets","install")
    def build_envs = "CTEST_PARALLEL_LEVEL=4 " + conf.get("build_env","")
    def prefixpath = conf.get("prefixpath","/opt/rocm")
    def setup_args = conf.get("setup_args","")
    // make sure all unit tests always run on develop branch
    def runAllUnitTests = (env.BRANCH_NAME == "develop") ? true : params.RUN_ALL_UNIT_TESTS
    echo "runAllUnitTests = ${runAllUnitTests}, RUN_ALL_UNIT_TESTS = ${params.RUN_ALL_UNIT_TESTS}"

    if (prefixpath != "/usr/local"){
        setup_args = setup_args + " -DCMAKE_PREFIX_PATH=${prefixpath} "
    }

    //cmake_env can overwrite default CXX variables.
    def cmake_envs
    if(!setup_args.contains("gfx1250")){
        cmake_envs = "CXX=${params.BUILD_COMPILER} CXXFLAGS='-Werror' " + conf.get("cmake_ex_env","")
    }
    else{ //use default compiler for gfx1250
        cmake_envs = "CXX=/opt/rocm/llvm/bin/clang++ CXXFLAGS='-Werror' " + conf.get("cmake_ex_env","")
    }

    if(runAllUnitTests)
    {
        config_targets = 'install'
        setup_args = ' -DBUILD_DEV=On -DCMAKE_INSTALL_PREFIX=../install' + setup_args
    } else{
        setup_args = ' -DBUILD_DEV=On' + setup_args
    }
    if (params.DISABLE_DL_KERNELS){
        setup_args = setup_args + " -DDISABLE_DL_KERNELS=ON "
    }

    setup_args = " -DCMAKE_BUILD_TYPE=release " + setup_args

    def pre_setup_cmd = """
            #!/bin/bash
            cd projects/composablekernel
            ulimit -c unlimited
            rm -rf build
            mkdir build
            rm -rf install
            mkdir install
            cd build
        """
    def invocation_tag=""
    if (setup_args.contains("gfx12")){
        invocation_tag="gfx12"
    }
    if (setup_args.contains("gfx11")){
        invocation_tag="gfx11"
    }
    if (setup_args.contains("gfx101")){
        invocation_tag="gfx101"
    }
    if (setup_args.contains("gfx103")){
        invocation_tag="gfx103"
    }
    if (setup_args.contains("gfx908")){
        invocation_tag="gfx908"
    }
    if (setup_args.contains("gfx90a")){
        invocation_tag="gfx90a"
    }
    if (setup_args.contains("gfx94")){
        invocation_tag="gfx94"
    }
    if (setup_args.contains("gfx95")){
        invocation_tag="gfx95"
    }
    echo "invocation tag: ${invocation_tag}"
    def redis_pre_setup_cmd = pre_setup_cmd
    if(check_host() && params.USE_SCCACHE && "${env.CK_SCCACHE}" != "null" && "${invocation_tag}" != "") {
        redis_pre_setup_cmd = pre_setup_cmd + """
            #!/bin/bash
            export ROCM_PATH=/opt/rocm
            export SCCACHE_ENABLED=true
            export SCCACHE_LOG_LEVEL=debug
            export SCCACHE_IDLE_TIMEOUT=14400
            export COMPILERS_HASH_DIR=/tmp/.sccache
            export SCCACHE_BIN=/usr/local/.cargo/bin/sccache
            export SCCACHE_EXTRAFILES=/tmp/.sccache/rocm_compilers_hash_file
            export SCCACHE_REDIS="redis://${env.CK_SCCACHE}"
            echo "connect = ${env.CK_SCCACHE}" >> ../script/redis-cli.conf
            export SCCACHE_BASEDIRS="${env.WORKSPACE}"
            export SCCACHE_C_CUSTOM_CACHE_BUSTER="${invocation_tag}"
            echo \$SCCACHE_C_CUSTOM_CACHE_BUSTER
            stunnel ../script/redis-cli.conf
            ../script/sccache_wrapper.sh --enforce_redis
        """
        try {
            def cmd1 = conf.get("cmd1", """
                    ${redis_pre_setup_cmd}
                """)
            sh cmd1
            setup_args = " -DCMAKE_HIP_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache -DCMAKE_C_COMPILER_LAUNCHER=sccache " + setup_args
        }
        catch(Exception err){
            echo "could not connect to redis server: ${err.getMessage()}. will not use sccache."
            def cmd2 = conf.get("cmd2", """
                    ${pre_setup_cmd}
                """)
            sh cmd2
        }
    }
    else{
        def cmd3 = conf.get("cmd3",  """
                ${pre_setup_cmd}
            """)
        sh cmd3
    }

    // reduce parallelism when compiling, clang uses too much memory
    def nt = nthreads()
    def cmd
    def setup_cmd
    def build_cmd
    def execute_cmd = conf.get("execute_cmd", "")
    //check the node gpu architecture
    def arch_name = check_arch_name()
    if(!setup_args.contains("NO_CK_BUILD")){
        if (params.NINJA_BUILD_TRACE) {
            echo "running ninja build trace"
        }
        if (params.RUN_BUILDER_TESTS && !setup_args.contains("-DCK_CXX_STANDARD=") && !setup_args.contains("gfx10") && !setup_args.contains("gfx11")) {
            setup_args = " -D CK_EXPERIMENTAL_BUILDER=ON "  + setup_args
        }
        setup_cmd = conf.get(
            "setup_cmd",
            """${cmake_envs} cmake -G Ninja ${setup_args} -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_CXX_FLAGS=" -O3 " .. """
        )

        // Smart-build: Only build if running all tests or forced
        // Otherwise, smart-build will determine what to build after cmake configure
        if (runAllUnitTests) {
            build_cmd = conf.get(
                "build_cmd",
                "${build_envs} ninja -j${nt} ${config_targets}"
            )
        } else {
            // Smart-build enabled: skip full build and execute_cmd (client examples)
            build_cmd = ""
            execute_cmd = ""
        }

        cmd = conf.get("cmd", """
            ${setup_cmd}
            ${build_cmd}
            ${execute_cmd}
        """)
    }
    else{
        cmd = conf.get("cmd", """
            ${execute_cmd}
        """)
    }

    echo cmd

    dir("projects/composablekernel/build"){
        // Start sccache monitoring
        if(check_host() && params.USE_SCCACHE && "${env.CK_SCCACHE}" != "null" && "${invocation_tag}" != "") {
            sh """
                chmod +x ../script/monitor_sccache_during_build.sh
                mkdir -p logs
                export SCCACHE_C_CUSTOM_CACHE_BUSTER="${invocation_tag}"
                ../script/monitor_sccache_during_build.sh build_monitor &
                MONITOR_PID=\$!
                echo "Monitor PID: \$MONITOR_PID"
                echo \$MONITOR_PID > monitor.pid
            """
        }
        try {
            //build CK
            sh cmd
            if (runAllUnitTests){
                // Archive artifacts if they were generated
                if (fileExists("ck_build_trace_${arch_name}.json")) {
                    archiveArtifacts "ck_build_trace_${arch_name}.json"
                }
                if (fileExists("clang_build_analysis_${arch_name}.log")) {
                    archiveArtifacts "clang_build_analysis_${arch_name}.log"
                }
                // Process ninja build trace after full build
                if(fileExists(".ninja_log")) {
                    sh "python3 ../script/ninja_json_converter.py .ninja_log --legacy-format --output ck_build_trace_${arch_name}.json"
                    archiveArtifacts "ck_build_trace_${arch_name}.json"
                    sh "python3 ../script/parse_ninja_trace.py ck_build_trace_${arch_name}.json"
                }

                if (params.NINJA_FTIME_TRACE) {
                    echo "running ClangBuildAnalyzer"
                    sh "/ClangBuildAnalyzer/build/ClangBuildAnalyzer  --all . clang_build.log"
                    sh "/ClangBuildAnalyzer/build/ClangBuildAnalyzer  --analyze clang_build.log > clang_build_analysis_${arch_name}.log"
                    archiveArtifacts "clang_build_analysis_${arch_name}.log"
                }
            }
        } catch (Exception buildError) {
            echo "Build failed: ${buildError.getMessage()}"
            throw buildError
        } finally {
            // Stop sccache monitoring
            if(check_host() && params.USE_SCCACHE && "${env.CK_SCCACHE}" != "null" && "${invocation_tag}" != "") {
                sh """
                    # Stop monitoring
                    if [ -f monitor.pid ]; then
                        MONITOR_PID=\$(cat monitor.pid)
                        kill \$MONITOR_PID 2>/dev/null || echo "Monitor already stopped"
                        rm -f monitor.pid
                    fi
                """
                
                // Archive the monitoring logs
                try {
                    archiveArtifacts artifacts: "logs/*monitor*.log", allowEmptyArchive: true
                } catch (Exception e) {
                    echo "Could not archive sccache monitoring logs: ${e.getMessage()}"
                }
            }
        }

        //run tests except when NO_CK_BUILD is set and except on gfx1250
        if(!setup_args.contains("NO_CK_BUILD")){
            // run unit tests unless building library for all targets
            // Note: This else block is when NINJA_BUILD_TRACE=false and BUILD_INSTANCES_ONLY=false
            // So no ninja trace processing needed here
            if (!params.BUILD_INSTANCES_ONLY){
                if (!runAllUnitTests){
                    // Smart Build: Run smart_build_and_test.sh
                    if( !setup_args.contains("gfx1250") ){
                    sh """
                        export WORKSPACE_ROOT=${env.WORKSPACE}
                        export PARALLEL=32
                        export NINJA_JOBS=${nt}
                        export ARCH_NAME=${arch_name}
                        export PROCESS_NINJA_TRACE=false
                        export NINJA_FTIME_TRACE=false
                        bash ../script/dependency-parser/smart_build_and_test.sh
                    """
                    }
                    else{ //add extra environment variables for gfx1250
                    sh """
                        export HSA_MODEL_LIB=/libhsakmtmodel.so
                        export HSA_MODEL_TOPOLOGY=/topology/mi450
                        export WORKSPACE_ROOT=${env.WORKSPACE}
                        export PARALLEL=32
                        export NINJA_JOBS=${nt}
                        export ARCH_NAME=${arch_name}
                        export PROCESS_NINJA_TRACE=false
                        export NINJA_FTIME_TRACE=false
                        bash ../script/dependency-parser/smart_build_and_smoke_test.sh
                    """
                    }
                }
                else{ //run all tests if runAllUnitTests = true
                    if(!setup_args.contains("gfx1250")){
                        echo "Full test suite requested (RUN_ALL_UNIT_TESTS=true or develop branch)"
                        sh "ninja -j${nt} install check"
                    }
                    else{ //on gfx1250 ffm run only smoke tests because regression tests will take forever
                        echo "Building for gfx1250"
                        sh """
                            export HSA_MODEL_LIB=/libhsakmtmodel.so
                            export HSA_MODEL_TOPOLOGY=/topology/mi450
                            ninja -j${nt} install smoke
                        """
                    }
                    if(params.BUILD_PACKAGES || params.BUILD_INSTANCES_ONLY){
                        echo "Build ckProfiler packages"
                        sh 'ninja -j64 package'
                        sh "mv composablekernel-ckprofiler_*.deb composablekernel-ckprofiler_1.4.0_amd64_${arch_name}.deb"
                        stash includes: "composablekernel-ckprofiler**.deb", name: "profiler_package_${arch_name}"
                    }
                }
                if (params.RUN_BUILDER_TESTS && !setup_args.contains("-DCK_CXX_STANDARD=") && !setup_args.contains("gfx10") && !setup_args.contains("gfx11")) {
                    sh 'ninja check-builder'
                }
            }
        }
    }

    if (params.RUN_CK_TILE_FMHA_TESTS){
        try{
            dir("projects/composablekernel"){
            	archiveArtifacts "perf_fmha_*.log"
            	stash includes: "perf_fmha_**.log", name: "perf_fmha_log_${arch_name}"
            }
        }
        catch(Exception err){
            echo "could not locate the requested artifacts: ${err.getMessage()}. will skip the stashing."
        }
    }
}

def buildAndTest(Map conf=[:]){
        def isMainBuild = conf.get("is_main_build", false)
        show_node_info()
        checkoutComposableKernel()
        def dockerOpts = get_docker_options()
        def image
        def retimage

        setGithubStatus("${env.STAGE_NAME}", 'pending', "Starting ${env.STAGE_NAME}")
        try {
            (retimage, image) = pullImage(conf)
            if (isMainBuild) {
                // GPU must be present for the main per-arch build; fail fast if absent
                withDockerContainer(image: image, args: dockerOpts) {
                    timeout(time: 2, unit: 'MINUTES'){
                        sh 'rocminfo | tee rocminfo.log'
                        if ( !runShell('grep -n "gfx" rocminfo.log') ){
                            throw new org.ck.NodeFault("GPU not found")
                        }
                        else{
                            echo "GPU is OK"
                        }
                    }
                }
            }
            withDockerContainer(image: image, args: dockerOpts) {
                timeout(time: 20, unit: 'HOURS')
                {
                    cmake_build(conf)
                    if (isMainBuild && !conf.get("setup_args","").contains("gfx1250")) {
                        //check whether to run performance tests on this node
                        def arch = check_arch_name()
                        if ( params.RUN_INDUCTOR_TESTS && arch == "gfx90a" ){
                                echo "Run inductor codegen tests"
                                sh "projects/composablekernel/script/run_inductor_tests.sh"
                        }
                        if ( params.RUN_CODEGEN_TESTS && arch == "gfx90a" ){
                                echo "Run hiprtc codegen tests"
                                sh """ cd projects/composablekernel/codegen && rm -rf build && mkdir build && cd build && \
                                        cmake -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_CXX_COMPILER="${params.BUILD_COMPILER}" .. && \
                                        make -j64 check """
                        }
                        // run performance tests, stash the logs, results will be processed on the master node
                        dir("projects/composablekernel/script"){
                            if (params.RUN_PERFORMANCE_TESTS){
                                if (params.RUN_FULL_QA && (arch == "gfx90a" || arch == "gfx942")){
                                    // run full tests on gfx90a or gfx942
                                    echo "Run full performance tests"
                                    sh "./run_full_performance_tests.sh 0 QA_${params.COMPILER_VERSION} ${env.BRANCH_NAME} ${NODE_NAME} ${arch}"
                                    archiveArtifacts "perf_*.log"
                                    stash includes: "perf_**.log", name: "perf_log_${arch}"
                                }
                                else if (!params.RUN_FULL_QA && (arch == "gfx90a" || arch == "gfx942")){
                                    // run standard tests on gfx90a or gfx942
                                    echo "Run performance tests"
                                    sh "./run_performance_tests.sh 0 CI_${params.COMPILER_VERSION} ${env.BRANCH_NAME} ${NODE_NAME} ${arch}"
                                    archiveArtifacts "perf_*.log"
                                    stash includes: "perf_**.log", name: "perf_log_${arch}"
                                }
                                else if ( arch != "gfx10"){
                                    // run basic tests on gfx11/gfx12/gfx908/gfx950, but not on gfx10, it takes too long
                                    echo "Run gemm performance tests"
                                    sh "./run_gemm_performance_tests.sh 0 CI_${params.COMPILER_VERSION} ${env.BRANCH_NAME} ${NODE_NAME} ${arch}"
                                    archiveArtifacts "perf_onnx_gemm_*.log"
                                    stash includes: "perf_onnx_gemm_**.log", name: "perf_log_${arch}"
                                }
                            }
                        }
                        if (params.hipTensor_test && arch == "gfx90a" ){
                            // build and test hipTensor on gfx90a node
                            gitNetRetry("checkout hipTensor") {
                                sh """#!/bin/bash
                                    git sparse-checkout add projects/hiptensor
                                    git checkout "${params.hipTensor_branch}"
                                """
                            }
                            sh """#!/bin/bash
                                cd projects/hiptensor && mkdir -p build &&
                                CC=hipcc CXX=hipcc cmake -Bbuild . -D CMAKE_PREFIX_PATH="${env.WORKSPACE}/projects/composablekernel/install" -DCMAKE_INSTALL_PREFIX="${env.WORKSPACE}/projects/hiptensor/install" &&
                                cmake --build build -- -j &&
                                cd build &&
                                make install &&
                                ctest -R 'quick' --output-on-failure --test-dir "${env.WORKSPACE}/projects/hiptensor/install/bin/hiptensor"
                            """
                        }
                    }
                }
            }
            setGithubStatus("${env.STAGE_NAME}", 'success', "Stage ${env.STAGE_NAME} passed")
        }
        catch (org.ck.NodeFault e)      { throw e }   // reroute handled by runOnHealthyNode
        catch (org.ck.TransientFault e) { throw e }   // retry handled by runOnHealthyNode
        catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e) { throw e }  // abort: no status update
        catch (Exception e){
                setGithubStatus("${env.STAGE_NAME}", 'failure', "Stage ${env.STAGE_NAME} failed")
                throw e
        }
        return retimage
}

// Deprecated alias for the build-only entry point unified into buildAndTest.
// Kept so develop's Jenkinsfile (and PRs branched from it) still resolve against
// this ck.groovy once it lands on develop. Remove when no open branch calls it.
def buildHipClangJobAndReboot(Map conf=[:]){
    return buildAndTest(conf)
}

def process_results(Map conf=[:]){
    checkoutComposableKernel()
    //use older image that has user jenkins
    def image = "${env.CK_DOCKERHUB}:ck_ub22.04_rocm6.3"

    setGithubStatus("${env.STAGE_NAME}", 'pending', 'Processing results...')
    try {
        try
        {
            echo "Pulling image: ${image}"
            def retimage = docker.image("${image}")
            withDockerRegistry([ credentialsId: "ck_docker_cred", url: "" ]) {
                retimage.pull()
            }
        }
        catch(Exception ex)
        {
            error "Unable to locate image: ${image}"
        }
    }
    catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e){
                setGithubStatus("${env.STAGE_NAME}", 'failure', "Stage ${env.STAGE_NAME} failed")
                throw e
    }

    withDockerContainer(image: image, args: '--cap-add=SYS_PTRACE --security-opt seccomp=unconfined -v=/var/jenkins/:/var/jenkins') {
        timeout(time: 15, unit: 'MINUTES'){
            try{
                dir("projects/composablekernel/script"){
                    if (params.RUN_CK_TILE_FMHA_TESTS){
                        try{
                            unstash "perf_fmha_log_gfx942"
                        }
                        catch(Exception err){
                            echo "could not locate the FMHA performance logs for gfx942: ${err.getMessage()}."
                        }
                        try{
                            unstash "perf_fmha_log_gfx90a"
                        }
                        catch(Exception err){
                            echo "could not locate the FMHA performance logs for gfx90a: ${err.getMessage()}."
                        }
                        try{
                            unstash "perf_fmha_log_gfx950"
                        }
                        catch(Exception err){
                            echo "could not locate the FMHA performance logs for gfx950: ${err.getMessage()}."
                        }

                    }
                    if (params.BUILD_INSTANCES_ONLY){
                        // unstash deb packages
                        try{
                            unstash "lib_package"
                            sh "sshpass -p ${env.ck_deb_pw} scp -o StrictHostKeyChecking=no composablekernel-*.deb ${env.ck_deb_user}@${env.ck_deb_ip}:/var/www/html/composable_kernel/"
                        }
                        catch(Exception err){
                            echo "could not locate lib_package."
                        }
                    }
                    if (params.BUILD_PACKAGES){
                        // unstash deb packages
                        try{
                            unstash "profiler_package_gfx90a"
                            sh "sshpass -p ${env.ck_deb_pw} scp -o StrictHostKeyChecking=no composablekernel-ckprofiler*.deb ${env.ck_deb_user}@${env.ck_deb_ip}:/var/www/html/composable_kernel/"
                        }
                        catch(Exception err){
                            echo "could not locate profiler_package_gfx90a."
                        }
                        try{
                            unstash "profiler_package_gfx942"
                            sh "sshpass -p ${env.ck_deb_pw} scp -o StrictHostKeyChecking=no composablekernel-ckprofiler*.deb ${env.ck_deb_user}@${env.ck_deb_ip}:/var/www/html/composable_kernel/"
                        }
                        catch(Exception err){
                            echo "could not locate profiler_package_gfx942."
                        }
                        try{
                            unstash "profiler_package_gfx950"
                            sh "sshpass -p ${env.ck_deb_pw} scp -o StrictHostKeyChecking=no composablekernel-ckprofiler*.deb ${env.ck_deb_user}@${env.ck_deb_ip}:/var/www/html/composable_kernel/"
                        }
                        catch(Exception err){
                            echo "could not locate profiler_package_gfx950."
                        }
                        try{
                            unstash "profiler_package_gfx12"
                            sh "sshpass -p ${env.ck_deb_pw} scp -o StrictHostKeyChecking=no composablekernel-ckprofiler*.deb ${env.ck_deb_user}@${env.ck_deb_ip}:/var/www/html/composable_kernel/"
                        }
                        catch(Exception err){
                            echo "could not locate profiler_package_gfx12."
                        }
                    }
                    else{
                        // unstash perf files to master
                        try{
                            unstash "perf_log_gfx90a"
                        }
                        catch(Exception err){
                            echo "could not locate the gfx90a performance logs: ${err.getMessage()}."
                        }
                        try{
                            unstash "perf_log_gfx942"
                        }
                        catch(Exception err){
                            echo "could not locate the gfx942 performance logs: ${err.getMessage()}."
                        }
                        try{
                            unstash "perf_log_gfx950"
                        }
                        catch(Exception err){
                            echo "could not locate the gfx950 performance logs: ${err.getMessage()}."
                        }
                        try{
                            unstash "perf_log_gfx908"
                        }
                        catch(Exception err){
                            echo "could not locate the gfx908 performance logs: ${err.getMessage()}."
                        }
                        try{
                            unstash "perf_log_gfx11"
                        }
                        catch(Exception err){
                            echo "could not locate the gfx11 performance logs: ${err.getMessage()}."
                        }
                        try{

                            unstash "perf_log_gfx12"
                        }
                        catch(Exception err){
                            echo "could not locate the gfx12 performance logs: ${err.getMessage()}."
                        }
                    }
                    // process the logs
                    sh "./process_perf_data.sh"
                }
                setGithubStatus("${env.STAGE_NAME}", 'success', "Stage ${env.STAGE_NAME} passed")
            }
            catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e){
                setGithubStatus("${env.STAGE_NAME}", 'failure', "Stage ${env.STAGE_NAME} failed")
                throw e
            }
            finally{
                echo "Finished processing performance test results"
            }
        }
    }
}

def run_downstream_tests(Map conf=[:]){
    show_node_info()
    checkoutComposableKernel()
    def dockerOpts = get_docker_options() + ' --group-add irc '

    setGithubStatus("${env.STAGE_NAME}", 'pending', "Starting ${env.STAGE_NAME}")
    try {
        try
        {
            echo "Pulling image: ${conf.image}"
            def retimage = docker.image("${conf.image}")
            withDockerRegistry([ credentialsId: "ck_docker_cred", url: "" ]) {
                retimage.pull()
            }
        }
        catch(Exception ex)
        {
            error "Unable to locate image: ${conf.image}"
        }
    }
    catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException e){
                setGithubStatus("${env.STAGE_NAME}", 'failure', "Stage ${env.STAGE_NAME} failed")
                throw e
    }

    withDockerContainer(image: conf.image, args: dockerOpts) {
        timeout(time: conf.get("timeoutHours", 2), unit: 'HOURS'){
            try{
                sh "rocminfo"
                sh "python3 --version"
                for (cmd in conf.execute_cmds) {
                    sh "${cmd}"
                }
                setGithubStatus("${env.STAGE_NAME}", 'success', "Stage ${env.STAGE_NAME} passed")
            }
            catch(e){
                echo "Throwing error exception while running ${env.STAGE_NAME}"
                echo 'Exception occurred: ' + e.toString()
                setGithubStatus("${env.STAGE_NAME}", 'error', "Stage ${env.STAGE_NAME} failed")
                throw e
            }
            finally{
                echo "Finished running ${env.STAGE_NAME}"
            }
        }
    }
}

def getPytorchTestsCmds() {
    return [
        "mkdir pytorch",
        "cp -r /var/jenkins/workspace/pytorch/* pytorch/",
        "ls -ltr pytorch",
        "python3 pytorch/tools/amd_build/build_amd.py",
        "cd pytorch && USE_ROCM_CK_SDPA=1 PYTORCH_ROCM_ARCH=gfx942 python3 setup.py develop"
    ]
}
def getAiterTestsCmds(String arch = "") {
    def cmds = [
        // Pre-compile FlyDSL MoE AOT cache before the tests.
        "cd /home/jenkins/workspace/aiter && AITER_AOT_IMPORT=1 HIP_VISIBLE_DEVICES=-1 GPU_ARCHS=${arch} python3 aiter/aot/flydsl/moe.py",
        "cd /home/jenkins/workspace/aiter && AITER_AOT_IMPORT=1 HIP_VISIBLE_DEVICES=-1 GPU_ARCHS=${arch} python3 aiter/aot/flydsl/mxfp4_moe.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_gemm_a8w8.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_gemm_a8w8_blockscale.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_mha.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_mha_varlen.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_batch_prefill.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_moe.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_moe_2stage.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_moe_blockscale.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_moe_ep.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_moe_sorting.py",
        "python3 /home/jenkins/workspace/aiter/op_tests/test_moe_tkw1.py"
    ]
    // test_moe_sorting_mxfp4.py requires gfx950 and must not run on gfx942
    if (arch != "gfx942") {
        cmds << "python3 /home/jenkins/workspace/aiter/op_tests/test_moe_sorting_mxfp4.py"
    }
    return cmds
}
def getFaTestsCmds() {
    return [
        "python3 -u -m pytest /home/jenkins/workspace/flash-attention/tests/test_flash_attn_ck.py"
    ]
}

def runFmhaPythonTests(String arch) {
    def resultDir = "fmha-python-results-${arch}"
    deleteDir()
    try {
        run_downstream_tests(
            image: "${env.CK_FMHA_PYTHON_IMAGE}",
            timeoutHours: 5,
            execute_cmds: [
                "mkdir -p ${resultDir}",
                """#!/bin/bash
set -euo pipefail
python3 -u -m pytest /opt/ck/example/ck_tile/01_fmha/python/tests \
    -q --tb=short -o cache_dir="\$PWD/${resultDir}/.pytest_cache" --junitxml=${resultDir}/pytest.xml 2>&1 | tee ${resultDir}/pytest.log
"""
            ])
    } finally {
        archiveArtifacts artifacts: "${resultDir}/*", allowEmptyArchive: true
        if (fileExists("${resultDir}/pytest.xml")) {
            junit testResults: "${resultDir}/pytest.xml"
        }
    }
}

def runGdpaPythonTests(String arch) {
    def resultDir = "gdpa-python-results-${arch}"
    deleteDir()
    try {
        run_downstream_tests(
            image: "${env.CK_GDPA_PYTHON_IMAGE}",
            timeoutHours: 2,
            execute_cmds: [
                "mkdir -p ${resultDir}",
                """#!/bin/bash
set -euo pipefail
python3 -u -m pytest /opt/ck/example/ck_tile/58_gdpa/python/tests \
    -q --tb=short -o cache_dir="\$PWD/${resultDir}/.pytest_cache" --junitxml=${resultDir}/pytest.xml 2>&1 | tee ${resultDir}/pytest.log
"""
            ])
    } finally {
        archiveArtifacts artifacts: "${resultDir}/*", allowEmptyArchive: true
        if (fileExists("${resultDir}/pytest.xml")) {
            junit testResults: "${resultDir}/pytest.xml"
        }
    }
}

// All static checks in one container on a single node: clang-format (always),
// cppcheck (when RUN_CPPCHECK), then the ASCII-only, CRLF and path-length
// checks. Combined into a single buildAndTest, driven by one Jenkinsfile stage,
// to keep the declarative pipeline's WorkflowScript under the JVM 64KB
// method-size limit and to avoid per-check checkout/container overhead.
//
// Every check runs from projects/composablekernel (cmake_build runs execute_cmd
// from .../build, so the single leading `cd ..` lands there); no check changes
// directory, so chaining them with && is equivalent to the previous separate
// invocations. Checks run sequentially and fail fast on the first failure.
def runStaticChecks() {
    def formatFiles = "find . -type f \\( -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.h.in' -o -name '*.hpp.in' -o -name '*.cpp.in' -o -name '*.cl' \\) -not -path '*/build/*' -not -path '*/include/rapidjson/*'"
    def checkFiles  = "find . -type f \\( -name '*.h' -o -name '*.hpp' -o -name '*.cpp' -o -name '*.h.in' -o -name '*.hpp.in' -o -name '*.cpp.in' -o -name '*.inc' -o -name '*.cl' \\) -not -path '*/build/*' -not -path '*/include/rapidjson/*'"

    def checks = []
    checks << """${formatFiles} | xargs -P 8 -I{} sh -c 'clang-format-18 -style=file {} | diff -u - {} || (echo "ERROR: {} needs formatting" && exit 1)'"""
    if (params.RUN_CPPCHECK) {
        checks << """/cppcheck/build/bin/cppcheck ../* -v -j \$(nproc) -I ../include -I ../profiler/include -I ../library/include \
            -D CK_ENABLE_FP64 -D CK_ENABLE_FP32 -D CK_ENABLE_FP16 -D CK_ENABLE_FP8 -D CK_ENABLE_BF16 -D CK_ENABLE_BF8 -D CK_ENABLE_INT8 \
            -D __gfx908__ -D __gfx90a__ -D __gfx942__ -D __gfx1030__ -D __gfx1100__ -D __gfx1101__ -D __gfx1102__ \
            -U __gfx803__ -U __gfx900__ -U __gfx906__ -U CK_EXPERIMENTAL_BIT_INT_EXTENSION_INT4 \
            --file-filter=*.cpp --force --enable=all --output-file=ck_cppcheck.log"""
    }
    checks << """${checkFiles} -print0 | xargs -0 -P 8 -n 64 script/check_ascii_only.sh"""
    checks << """${checkFiles} -print0 | xargs -0 -P 8 -n 64 script/check_no_crlf.sh"""

    // The path-length check (ROCM-29381) deliberately does NOT live here. This
    // stage is gated on SHOULD_RUN_CI, which is false for a change touching only
    // docs, Markdown, .github or .gitignore -- categories that can still carry an
    // over-long path. See runPathLengthCheck(), called unconditionally from the
    // "Determine CI Execution" stage.

    buildAndTest(
        setup_args: "NO_CK_BUILD",
        setup_cmd: "",
        build_cmd: "",
        execute_cmd: "cd .. && " + checks.join(" && ")
    )

    if (params.RUN_CPPCHECK) {
        archiveArtifacts "build/ck_cppcheck.log"
    }
}

def runFullGroupedConvTileTests() {
    buildAndTest(
        setup_args: "NO_CK_BUILD",
        build_type: 'Release',
        execute_cmd: """
            cmake .. --preset dev-gfx90a -D CK_TILE_DISPATCHER=ON -DDISPATCHER_RULE_SET=tests && \
            make -j64 test_grouped_convnd_fwd_tile test_grouped_convnd_bwd_weight_tile test_grouped_convnd_bwd_data_tile && \
            ./bin/test_grouped_convnd_bwd_weight_tile && \
            ./bin/test_grouped_convnd_bwd_data_tile && \
            ./bin/test_grouped_convnd_fwd_tile"""
    )
}

def runGroupedConvLargeCaseTests() {
    buildAndTest(
        setup_args: "NO_CK_BUILD",
        build_type: 'Release',
        execute_cmd: """
            cmake .. --preset dev-gfx90a && \
            make -j64 test_grouped_convnd_fwd_large_cases test_grouped_convnd_bwd_data_large_cases test_grouped_convnd_fwd_bias_clamp_large_cases && \
            ./bin/test_grouped_convnd_fwd_large_cases && \
            ./bin/test_grouped_convnd_bwd_data_large_cases && \
            ./bin/test_grouped_convnd_fwd_bias_clamp_large_cases"""
    )
}

def runComprehensiveConvDatasetTests() {
    buildAndTest(
        setup_args: "NO_CK_BUILD",
        build_type: 'Release',
        execute_cmd: """
            cd ../build && \
            cmake .. --preset dev-gfx90a && \
            make -j64 test_grouped_convnd_fwd_dataset_xdl \
                      test_grouped_convnd_bwd_data_dataset_xdl \
                      test_grouped_convnd_bwd_weight_dataset_xdl && \
            cd ../test_data && \
            ./generate_test_dataset.sh small && \
            cd ../build && \
            ./bin/test_grouped_convnd_fwd_dataset_xdl && \
            ./bin/test_grouped_convnd_bwd_data_dataset_xdl && \
            ./bin/test_grouped_convnd_bwd_weight_dataset_xdl"""
    )
}

@NonCPS
String _dispatcherPerfCmd(String compiler, String gpuTarget, String samplingTier,
                          String gemmDatatype, String gemmLayout, String multiLayout,
                          String quantDatatype, String quantLayout,
                          String problemSizes, String problemConfigs,
                          String multiAbdConfigs, String perOpInstances) {
    // All operators whose CMakeLists list both gfx942 and gfx950 in DESIRED_TARGETS
    // run on both arches. Two ops remain gfx950-only:
    //
    //   gemm_bquant: gemm_bquant_utils pins _NAME_ONLY_GFX_ARCH = "gfx950" and its
    //     _MX_VARIANTS hard-require gfx950. gemm_aquant and gemm_abquant used to
    //     sit here on the claim that all three had SUPPORTED_ARCHS = ("gfx950",);
    //     that was never true of those two (gemm_aquant_utils allows
    //     gfx90a/gfx942/gfx950, gemm_abquant_utils gfx942/gfx950), so they now run
    //     on both arches alongside the correctness lane.
    //
    //   mx_gemm: CMakeLists filters with `target MATCHES "^gfx950"`, so
    //     benchmark_mx_gemm_all is never created for gfx942 and ninja would fail on
    //     an unknown target. Also has no fp16 path (MX_GEMM_DATATYPE defaults to
    //     fp4;fp8), hence quantDatatype below.
    //
    // gemm_preshuffle, gemm_rowcolquant, gemm_tensor_quant and contraction_multi_abd
    // are no longer deferred: the bridges landed on develop (#10439), preshuffle
    // rides gemm_utils.py via variant="preshuffle" rather than needing its own
    // bridge, and contraction_multi_abd_benchmark.py is now written.
    //
    // Every op below MUST carry an explicit <OP>_MAX_INSTANCES -- see the budget
    // comment in runDispatcherPerfTests. Omitting it on one op re-divides the
    // shared TILE_ENGINE_SAMPLING_TIER pool and silently shrinks coverage for
    // every other op in the lane.
    //
    // TEMPORARY -- GEMM_PRESHUFFLE_CONFIG_FILE below pins gemm_preshuffle to its
    // small configs/default_ci_config.json instead of the default_config.json
    // sweep. Remove that one -D line once the compiler fix lands.
    //
    // clang-23 in the ROCm 10.0 image recurses without bound inside the
    // amdgpu-attributor pass on some preshufflev2 instances:
    // Attributor::getAssumedSimplifiedValues -> AAPotentialValuesFloating::updateImpl
    // -> Attributor::updateAA -> getOrCreateAAFor<AAPotentialValues> -> repeat,
    // for ~250 frames until the 8 MB cc1 thread stack is gone. clang dies with
    // SIGSEGV and ninja reports [code=134], so the lane is red before a single
    // benchmark runs. Six targets took it down in PR-12521 build #3 (gfx950):
    //   192x64x128_2x2x1_16x16x16, 192x128x128_2x2x1_16x16x16,
    //   192x256x64_1x4x1_32x32x8 (both persistent variants),
    //   256x64x128_2x2x1_16x16x16, 256x128x64_1x4x1_16x16x16.
    //
    // Pinning the config rather than capping tile_m, because tile_m does not
    // separate the crashing shapes from the healthy ones: 24 of the 58 instances
    // that build reached had tile_m >= 192 and only 6 crashed --
    // 192x192x64_2x2x1_16x16x16 and 256x256x64_2x2x1_16x16x16 compile fine.
    // Neither m_repeat nor k_repeat nor their product draws the line either.
    // There is no sound CK-side predicate here, so the honest mitigation is a
    // small known-good instance set, not a guess dressed up as a filter.
    //
    // Not gated on gfx950 either, even though that is the only arch observed to
    // crash: tile_engine/sampling/seed.py seeds the sample from the DATE and the
    // target, so gfx942 simply draws a different 64 each day and has no claim to
    // being safe. Same mechanism CONTRACTION_MULTI_ABD_CONFIG_FILE already uses
    // below. Cost is coverage, not signal: the lane still codegens, builds, links
    // and launches the operator, which is what it exists to prove. The CI config
    // yields 4 instances on both arches (verified with --list_kernels), so
    // benchmark_gemm_preshuffle_all stays non-empty and the driver still has
    // kernels to discover.
    def cmd = """
            cmake -G Ninja -D CMAKE_PREFIX_PATH=/opt/rocm \
                -D BUILD_CK_TILE_ENGINE="ON" \
                -D CMAKE_CXX_COMPILER="${compiler}" \
                -D CMAKE_BUILD_TYPE=Release \
                -D GPU_TARGETS="${gpuTarget}" \
                -D GEMM_UNIVERSAL_DATATYPE="${gemmDatatype}" \
                -D GEMM_UNIVERSAL_LAYOUT="${gemmLayout}" \
                -D GEMM_UNIVERSAL_MAX_INSTANCES=${perOpInstances} \
                -D BATCHED_GEMM_DATATYPE="fp16" \
                -D BATCHED_GEMM_LAYOUT="rcr" \
                -D BATCHED_GEMM_MAX_INSTANCES=${perOpInstances} \
                -D BATCHED_CONTRACTION_DATATYPE="fp16" \
                -D BATCHED_CONTRACTION_LAYOUT="rcr" \
                -D BATCHED_CONTRACTION_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_STREAMK_DATATYPE="${gemmDatatype}" \
                -D GEMM_STREAMK_LAYOUT="${gemmLayout}" \
                -D GEMM_STREAMK_MAX_INSTANCES=${perOpInstances} \
                -D GROUPED_GEMM_DATATYPE="${gemmDatatype}" \
                -D GROUPED_GEMM_LAYOUT="${gemmLayout}" \
                -D GROUPED_GEMM_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_MULTI_D_DATATYPE="${gemmDatatype}" \
                -D GEMM_MULTI_D_LAYOUT="${multiLayout}" \
                -D GEMM_MULTI_D_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_MULTI_ABD_DATATYPE="${gemmDatatype}" \
                -D GEMM_MULTI_ABD_LAYOUT="${multiLayout}" \
                -D GEMM_MULTI_ABD_MAX_INSTANCES=${perOpInstances} \
                -D GROUPED_GEMM_ROWCOLQUANT_DATATYPE="${quantDatatype}" \
                -D GROUPED_GEMM_ROWCOLQUANT_LAYOUT="${quantLayout}" \
                -D GROUPED_GEMM_ROWCOLQUANT_MAX_INSTANCES=${perOpInstances} \
                -D GROUPED_GEMM_TENSORQUANT_DATATYPE="${quantDatatype}" \
                -D GROUPED_GEMM_TENSORQUANT_LAYOUT="${quantLayout}" \
                -D GROUPED_GEMM_TENSORQUANT_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_ROWCOLQUANT_DATATYPE="${quantDatatype}" \
                -D GEMM_ROWCOLQUANT_LAYOUT="${quantLayout}" \
                -D GEMM_ROWCOLQUANT_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_TENSOR_QUANT_DATATYPE="${quantDatatype}" \
                -D GEMM_TENSOR_QUANT_LAYOUT="${quantLayout}" \
                -D GEMM_TENSOR_QUANT_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_PRESHUFFLE_DATATYPE="${gemmDatatype}" \
                -D GEMM_PRESHUFFLE_LAYOUT="${gemmLayout}" \
                -D GEMM_PRESHUFFLE_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_PRESHUFFLE_CONFIG_FILE=default_ci_config.json \
                -D GEMM_AQUANT_DATATYPE="${quantDatatype}" \
                -D GEMM_AQUANT_LAYOUT="${quantLayout}" \
                -D GEMM_AQUANT_MAX_INSTANCES=${perOpInstances} \
                -D GEMM_ABQUANT_DATATYPE="${quantDatatype}" \
                -D GEMM_ABQUANT_LAYOUT="${quantLayout}" \
                -D GEMM_ABQUANT_MAX_INSTANCES=${perOpInstances} \
                -D CONTRACTION_MULTI_ABD_DATATYPE="fp16" \
                -D CONTRACTION_MULTI_ABD_LAYOUT="rcr" \
                -D CONTRACTION_MULTI_ABD_MAX_INSTANCES=${perOpInstances} \
                -D CONTRACTION_MULTI_ABD_CONFIG_FILE=smoke_ci_config.json"""
    if (gpuTarget == "gfx950") {
        cmd += """ \
                -D GEMM_BQUANT_DATATYPE="${quantDatatype}" \
                -D GEMM_BQUANT_LAYOUT="${quantLayout}" \
                -D GEMM_BQUANT_MAX_INSTANCES=${perOpInstances} \
                -D MX_GEMM_DATATYPE="${quantDatatype}" \
                -D MX_GEMM_LAYOUT="${quantLayout}" \
                -D MX_GEMM_MAX_INSTANCES=${perOpInstances}"""
    }
    cmd += """ \
                -D TILE_ENGINE_SAMPLING_TIER=${samplingTier} .. && \
            ninja -j\$(nproc) benchmark_gemm_universal_all benchmark_batched_gemm_all benchmark_batched_contraction_all benchmark_gemm_streamk_all benchmark_grouped_gemm_all benchmark_gemm_multi_d_all benchmark_gemm_multi_abd_all benchmark_grouped_gemm_rowcolquant_all benchmark_grouped_gemm_tensorquant_all benchmark_gemm_rowcolquant_all benchmark_gemm_tensor_quant_all benchmark_gemm_preshuffle_all benchmark_gemm_aquant_all benchmark_gemm_abquant_all benchmark_contraction_multi_abd_all"""
    if (gpuTarget == "gfx950") {
        cmd += " benchmark_gemm_bquant_all benchmark_mx_gemm_all"
    }
    cmd += """ && \
            python3 ../tile_engine/ops/gemm/gemm_universal/gemm_universal_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_universal_results.json && \
            python3 ../tile_engine/ops/gemm/batched_gemm/batched_gemm_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json batched_gemm_results.json && \
            python3 ../tile_engine/ops/gemm/batched_contraction/batched_contraction_benchmark.py . --problem-configs ${problemConfigs} --warmup 5 --repeat 5 --verbose --json batched_contraction_results.json && \
            python3 ../tile_engine/ops/gemm_streamk/gemm_streamk_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_streamk_results.json && \
            python3 ../tile_engine/ops/gemm/grouped_gemm/grouped_gemm_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json grouped_gemm_results.json && \
            python3 ../tile_engine/ops/gemm/gemm_multi_d/gemm_multi_d_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_multi_d_results.json && \
            python3 ../tile_engine/ops/gemm/gemm_multi_abd/gemm_multi_abd_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_multi_abd_results.json && \
            python3 ../tile_engine/ops/gemm/grouped_gemm_quant/grouped_gemm_rowcolquant/grouped_gemm_rowcolquant_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json grouped_gemm_rowcolquant_results.json && \
            python3 ../tile_engine/ops/gemm/grouped_gemm_quant/grouped_gemm_tensorquant/grouped_gemm_tensorquant_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json grouped_gemm_tensorquant_results.json && \
            python3 ../tile_engine/ops/gemm/block_scale_gemm/gemm_rowcolquant/gemm_rowcolquant_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_rowcolquant_results.json && \
            python3 ../tile_engine/ops/gemm/block_scale_gemm/gemm_tensor_quant/gemm_tensor_quant_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_tensor_quant_results.json && \
            python3 ../tile_engine/ops/gemm/gemm_preshuffle/gemm_preshuffle_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_preshuffle_results.json && \
            python3 ../tile_engine/ops/gemm/block_scale_gemm/gemm_aquant/gemm_aquant_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_aquant_results.json && \
            python3 ../tile_engine/ops/gemm/block_scale_gemm/gemm_abquant/gemm_abquant_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_abquant_results.json && \
            python3 ../tile_engine/ops/gemm/contraction_multi_abd/contraction_multi_abd_benchmark.py . --problem-configs ${multiAbdConfigs} --warmup 5 --repeat 5 --verbose --json contraction_multi_abd_results.json"""
    if (gpuTarget == "gfx950") {
        cmd += """ && \
            python3 ../tile_engine/ops/gemm/block_scale_gemm/gemm_bquant/gemm_bquant_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json gemm_bquant_results.json && \
            python3 ../tile_engine/ops/gemm/mx_gemm/mx_gemm_benchmark.py . --problem-sizes ${problemSizes} --warmup 5 --repeat 5 --verbose --json mx_gemm_results.json"""
    }
    return cmd
}

// Archive a dispatcher lane's result JSON as <arch>_<name>. The gfx942 and gfx950
// lanes are parallel branches of one build writing the same names, and Jenkins
// keeps one artifact per path, so unprefixed the last lane silently replaces the
// other arch's results (tile_engine JSON has no arch field). Paths are spelled
// out because execute_cmd runs in the build dir while archiveArtifacts resolves
// against the workspace root. Never throws: callers are finally blocks, where on
// a cmake/ninja failure no JSON exists and a throw would mask the real error.
def archiveArchResults(String arch, String glob) {
    def buildDir = "projects/composablekernel/build"
    sh(returnStatus: true, script: "cd ${buildDir} && for f in ${glob}; do mv \"\$f\" \"${arch}_\$f\"; done")
    archiveArtifacts artifacts: "${buildDir}/${arch}_${glob}", allowEmptyArchive: true
}

// Benchmark ahead-of-time tile_engine instances at smoke coverage: one dtype,
// one layout, one problem size, and a fixed per-op AOT instance cap. Sized to
// catch codegen/build/launch breakage on demand without booking a GPU node for
// the length of a full sweep.
//
// Covers every operator that has a dispatcher bridge, so the AOT instance path
// gets the same operator coverage runDispatcherCorrectnessTests gives the JIT
// path. The two are gated separately and neither substitutes for the other:
// correctness JIT-builds each config with hipcc and checks it against a host
// reference, while this lane exercises tile_engine's codegen, instance builder
// and benchmark harness.
def runDispatcherPerfTests(String compiler, String gpuTarget = "gfx942") {
    def samplingTier   = "500"
    def gemmDatatype   = "fp16"
    def gemmLayout     = "rcr"
    def problemSizes   = '"1024,1024,1024"'
    def problemConfigs = '"g=2;m=1024;n=1024;k=1024"'
    // contraction_multi_abd cannot share problemConfigs above. Its kernels are
    // compiled with CONTRACTION_MULTI_ABD_NUM_DIM_M/N = 2 (CMakeLists defaults,
    // baked into the kernel name as g1_m2_n2_k1), and the executable rejects a
    // dim list whose LENGTH differs from the compiled count -- "m=1024" is one M
    // dimension where the kernel wants two, which is EXIT_FAILURE for every
    // kernel, not a smaller problem. Extents are the product of each list, so
    // m=4,256 is M=1024: same 1024^2 x 64 problem, expressed at the right arity.
    // 1024 is also a multiple of the smoke config's 256x256x64 tile, which has
    // pad_m/n/k all false.
    def multiAbdConfigs = '"g=2;m=4,256;n=4,256;k=64"'
    // gemm_multi_d and gemm_multi_abd take 4-character layouts (A, B, D, E),
    // not the 3-character rcr the other ops use. Passing rcr here is not a
    // narrower selection, it is a parse error in the instance builder.
    def multiLayout    = "rcrr"
    // Pin instances per op rather than letting TILE_ENGINE_SAMPLING_TIER divide
    // itself up. That tier is a *total* budget split evenly across whichever ops
    // have a non-empty <OP>_DATATYPE (tile_engine/ops/gemm/CMakeLists.txt:16-23),
    // so every operator added below would silently shrink the coverage of the
    // ones already here -- gfx942 alone would have gone 125 -> 55 instances per
    // op. An explicit <OP>_MAX_INSTANCES wins over the allocated value (same
    // file, :50-59), which keeps lane cost fixed and independent of how many ops
    // the lane happens to build. The tier is still passed: each op also forwards
    // it to the sampler as --tier, where it picks the sampling strategy.
    //
    // One dtype and one layout per op is also load-bearing, not just smoke
    // sizing: the per-op budget is divided again across (dtype x layout) combos
    // with integer truncation, so a multi-combo op can floor a combo to zero
    // instances and build nothing.
    def perOpInstances = "64"
    // Operator distribution across arches -- see _dispatcherPerfCmd for the
    // per-op rationale. Summary:
    //
    //   Both arches: gemm_universal, batched_gemm, batched_contraction,
    //     gemm_streamk, grouped_gemm, gemm_multi_d, gemm_multi_abd,
    //     grouped_gemm_rowcolquant, grouped_gemm_tensorquant, gemm_rowcolquant,
    //     gemm_tensor_quant, gemm_preshuffle, gemm_aquant, gemm_abquant,
    //     contraction_multi_abd.
    //     All have gfx950 in their DESIRED_TARGETS and no Python-level arch gate
    //     that excludes gfx942.
    //
    //   gfx950 only: gemm_bquant, mx_gemm.
    //     gemm_bquant: gemm_bquant_utils pins _NAME_ONLY_GFX_ARCH = "gfx950" and
    //     its _MX_VARIANTS hard-require gfx950.
    //     mx_gemm: CMakeLists filters with `target MATCHES "^gfx950"`, so the
    //     benchmark_mx_gemm_all target is never created for gfx942; also has no
    //     fp16 path, hence quantDatatype below.
    //
    // contraction_multi_abd is the one op whose CI config is named
    // smoke_ci_config.json rather than default_ci_config.json, so it is selected
    // explicitly via CONTRACTION_MULTI_ABD_CONFIG_FILE. It also takes
    // --problem-configs (g/m/n/k), not --problem-sizes, like batched_contraction
    // -- but with its own multiAbdConfigs, for the dim-arity reason noted above.
    def quantDatatype  = "fp8"
    def quantLayout    = "rcr"
    // Stream-K below is tile_engine/ops/gemm_streamk/ (top level), not
    // tile_engine/ops/gemm/gemm_streamk/. Two paths exist: the top-level tree is
    // the native Tile Engine build this lane runs (CMakeLists, instance builder,
    // benchmark). The nested one holds only configs/default_config.json, which is
    // the default sweep of the Dispatcher bridge driver
    // (tile_engine/ops/gemm/streamk_gemm_full_benchmark.py), not of this lane.
    // Edit the top-level tree to change what this lane builds.
    def execute_cmd = _dispatcherPerfCmd(compiler, gpuTarget, samplingTier, gemmDatatype, gemmLayout, multiLayout, quantDatatype, quantLayout, problemSizes, problemConfigs, multiAbdConfigs, perOpInstances)
    try {
        buildAndTest(setup_args: "NO_CK_BUILD", build_type: 'Release', execute_cmd: execute_cmd)
    } finally {
        // finally, not a trailing call: a red lane is exactly when the per-kernel
        // JSON is worth having, and buildAndTest throws on failure.
        //
        // *_results.json, NOT dispatcher_*: this lane drives tile_engine's own
        // benchmark drivers, and every file it produces is a tile_engine JSON
        // (gemm_universal_results.json, gemm_aquant_results.json, ...). Nothing
        // here is written with a dispatcher_ prefix -- only the correctness lane
        // writes those -- so the narrower glob matched zero files and
        // allowEmptyArchive turned that into a silent success.
        //
        // The signal that the run actually produced results comes from the
        // drivers, which exit non-zero when no kernels were discovered or the
        // result set is empty, and record launches_attempted/succeeded/failed in
        // each JSON.
        archiveArchResults(gpuTarget, "*_results.json")
    }
}

// Which GEMM variants of test_gemm_search_space.py each arch can run.
//
// stream_k used to be gfx942-only here, attributed to the "TODO: add gfx950" in
// tile_engine/ops/gemm_streamk/CMakeLists.txt. That was the wrong cause: this
// path never touches those AOT targets -- test_gemm_search_space drives
// gemm_utils, which JIT-builds each config with hipcc and --offload-arch, and
// neither gemm_utils nor the sweep tables carry any stream_k arch guard. The
// real blocker was the fp8/bf8 encoding mismatch on gfx950, which is fixed (see
// dispatcherSweepDtypesFor below). The CMake TODO is still worth resolving, but
// as AOT hygiene, not as a gate on this lane.
//
// gfx1201 is absent on purpose, and the Jenkinsfile has no gfx1201 dispatcher
// stage for the same reason: gemm_utils._SUPPORTED_ARCHES is
// (gfx90a, gfx942, gfx950), so test_gemm_search_space.py raises
//   ValueError: Unsupported GPU architecture 'gfx1201'
// before it ever reaches the GPU. Widening that guard does not help -- with it
// widened, expand_sweep returns 0 configs for gfx1201 in all 16 dtype x layout
// strata of default_ci_config.json, because RDNA4 is warp_size 32 and every
// warp tile that config names is 64 wide, and the runner then exits 1 on "no
// configs to run". Covering RDNA4 needs real gfx1201 tile coverage first.
def dispatcherGemmVariantsFor(String arch) {
    switch (arch) {
        case "gfx942":
        case "gfx950":  return ["grouped", "multi_d", "multi_abd", "stream_k"]
        default:        return []
    }
}

// Which dtypes the GEMM sweeps may ask for on each arch.
//
// gfx950 used to be fp16/bf16 only. Not because the hardware lacks fp8, but
// because the dispatcher's fp8 path was gfx942-shaped on both ends: the JIT
// handed hipcc only --offload-arch, so gfx950 kernels fell into the FNUZ #else
// branch of ck_tile/core/numeric/float8.hpp on the host pass while the device
// pass and the fp8 MFMA used OCP -- and the numpy reference in gemm_utils.py was
// unconditionally FNUZ. Three encodings, one test; the strata passed only because
// the parity gates are loose. Both halves are fixed now:
//
//   * Device: gemm_utils._build_compile_jobs appends ocp_arch_defines(gfx_arch)
//     (-DCK_USE_OCP_FP8 -DCK_TILE_USE_OCP_FP8), matching what CMake does for a
//     gfx950 build and what the quant bridges already did for their own JIT.
//   * Host: the gemm_utils fp8/bf8 codec is arch-aware -- _fp8_decode_table
//     carries both formats and is verified byte-for-byte against ml_dtypes, and
//     numpy_dtype_for picks e4m3fn/e5m2 vs e4m3fnuz/e5m2fnuz from the arch.
//
// dispatcher_common.fp8_uses_ocp is the single predicate behind both, so they
// cannot drift apart again.
def dispatcherSweepDtypesFor(String arch) {
    switch (arch) {
        case "gfx942":
        case "gfx950":  return "fp16,bf16,fp8,bf8"
        default:        return "fp16,bf16"
    }
}

// One test_gemm_search_space.py invocation for a non-standard GEMM variant.
//
// layouts are deliberately omitted: the runner picks per-variant defaults
// (multi_d/multi_abd are fp16/rcrr-only, so naming the standard 4x4 matrix here
// would enumerate configs that variant cannot build). --elementwise-op is
// likewise omitted, so multi_d sweeps the MultiDAdd/MultiDMultiply x num_d
// {1,2} matrix from gemm_multi_d/configs/default_ci_config.json. Passing
// PassThrough here would make the lane vacuous: it discards the D tensors on
// both the device and reference sides, so the fusion under test is never run.
//
// dtypes are omitted for the same reason -- except for "grouped", whose
// _VARIANT_DEFAULTS entry in test_gemm_search_space.py is the full
// fp16,bf16,fp8,bf8 list and would otherwise put fp8/bf8 back on gfx950 through
// the side door. multi_d/multi_abd default to fp16 alone and must keep doing so,
// which is why this is not applied to every variant. stream_k shares the full
// list but is gfx942-only, so it is unaffected either way.
//
// The budget stays far under the standard sweep's 64 because each variant
// JIT-compiles its own .so set and these run in addition to, not instead of,
// that sweep -- 16 is enough to prove each variant still builds and matches its
// reference.
def dispatcherVariantCmd(String arch, String variant) {
    def budget = 16
    def dtypeArg = (variant == "grouped") ? " --dtypes ${dispatcherSweepDtypesFor(arch)}" : ""
    return """python3 ../dispatcher/tests/test_gemm_search_space.py \
                --variant ${variant} \
                --arch ${arch}${dtypeArg} \
                --budget ${budget} \
                --warmup 5 \
                --repeat 5 \
                --size 1024 \
                --json dispatcher_${variant}_results.json"""
}

// Verify JIT-compiled dispatcher kernels against a host reference.
//
// The lane runs the whole operator set for the arch -- every dispatcher operator
// with a bridge on develop -- 13 of them. A developer touching the bridge needs
// pre-merge signal on all of them, and a lane covering four cannot give that.
// Cost is held down by the search budget instead: --budget 64 for the standard
// sweep, --budget 16 for each variant sweep.
//
// The layout list stays at the full 4 on purpose, as does the dtype list on
// gfx942: the sweep samples per stratum, so even 64 spreads ~4 configs across
// all 16 dtype x layout combinations rather than testing one combination
// deeply. gfx950 runs 2 dtypes x 4 layouts -- see dispatcherSweepDtypesFor.
//
// ---------------------------------------------------------------------------
// Coverage against the 20 dispatcher operators with a bridge on develop.
//
// Operators covered by this lane (all grouped_gemm / dispatcher-bridge variants):
//   gemm_universal, grouped_gemm, multi_d_gemm (4 layouts), multi_abd_gemm,
//   batched_gemm, batched_contraction (fp16+bf16+fp32), stream_k,
//   grouped_gemm_rowcolquant, grouped_gemm_tensorquant,
//   grouped_gemm_aquant, grouped_gemm_abquant (both arches),
//   grouped_gemm_bquant C4 (fp8/bf8) + C (fp8i4/bf8i4) + H3 (mx_*),
//   mx_gemm.
// The last two lines are gfx950 only -- mx_gemm and bquant H3 for an ISA
// limitation (no scale-MFMA builtins on gfx942), bquant C4/C pending one
// validating gfx942 run. See the gate comment further down.
//
// Also covered, added once their bridges landed on develop (#10439):
//   gemm_rowcolquant, gemm_tensorquant, gemm_aquant, gemm_abquant (both
//   arches), gemm_bquant (gfx950 only), preshuffled_gemm,
//   batched_contraction_multi_abd.
//
// NAMING TRAP -- the single-GEMM and grouped ops differ by one token and sit on
// adjacent lines in the chain below. They are different tests against different
// bridges, and neither substitutes for the other:
//   test_rowcolquant_*      / test_tensorquant_*   -> GROUPED  (grouped_gemm_*_utils)
//   test_gemm_rowcolquant_* / test_tensor_quant_*  -> single GEMM (gemm_*_utils)
//   test_{a,ab,b}quant_*      -> GROUPED  (grouped_gemm_{a,ab,b}quant_utils)
//   test_gemm_{a,ab,b}quant_* -> single GEMM (gemm_{a,ab,b}quant_utils)
// Deleting a "duplicate-looking" line here silently drops a whole operator.
//
// All 20 bridged ops are invoked. Nineteen are fully covered; one
// (grouped_gemm_bquant non-rcr layouts) runs but over a narrowed surface.
//
// One non-obvious detail: gemm_universal's int8 coverage comes from
// test_gemm_parity.py's _INT_DTYPES, not from the sweep. test_gemm_search_space
// has no int8 stratum, so dropping the parity call would drop int8 entirely.
// That is why it is invoked here and why its skip path now exits 77 rather
// than 0.
//
// Known gaps in the bridged ops, deliberately not closed here:
//
//   grouped_gemm_{a,ab,b}quant     All three config builders hardcode
//   non-rcr layouts                layout="rcr", and the ctypes libs assert
//                                  packed rcr strides, so a non-rcr kernel
//                                  would build and then be rejected at every
//                                  call. Fixing requires ctypes stride
//                                  derivation from the compile-time layout
//                                  types (see plan Step 7).
// ---------------------------------------------------------------------------
@NonCPS
String _dispatcherCorrectnessBaseCmd(String arch, String compiler, String dtypes, int budget) {
    return """
        run_ok() { rc=0; "\$@" || rc=\$?; if [ \$rc -eq 77 ]; then echo "SKIP(77): \$*"; return 0; fi; return \$rc; } && \
        pip3 install --target /tmp/ci_py_pkgs --quiet ml_dtypes==0.6.0 && \
        export PYTHONPATH=/tmp/ci_py_pkgs\${PYTHONPATH:+:\$PYTHONPATH} && \
        cmake -G Ninja -D CMAKE_PREFIX_PATH=/opt/rocm \
            -D CMAKE_CXX_COMPILER="${compiler}" \
            -D CMAKE_HIP_COMPILER="${compiler}" \
            -D CMAKE_BUILD_TYPE=Release \
            -D GPU_TARGETS="${arch}" \
            -S ../dispatcher \
            -B ../dispatcher/build && \
        ninja -C ../dispatcher/build -j\$(nproc) ck_tile_dispatcher && \
        python3 ../dispatcher/tests/test_gemm_search_space.py \
            --arch ${arch} \
            --dtypes ${dtypes} \
            --layouts rcr,rrr,crr,ccr \
            --budget ${budget} \
            --warmup 5 \
            --repeat 5 \
            --size 1024 \
            --json dispatcher_gemm_results.json && \
        run_ok python3 ../dispatcher/tests/test_gemm_parity.py && \
        run_ok python3 ../dispatcher/tests/test_batched_gemm_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_batched_contraction_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_grouped_gemm_gpu_correctness.py && \
        run_ok python3 ../dispatcher/tests/test_multi_d_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_multi_abd_gpu_correctness.py && \
        run_ok python3 ../dispatcher/tests/test_rowcolquant_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_tensorquant_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_gemm_rowcolquant_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_tensor_quant_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_preshuffle_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_contraction_multi_abd_gpu_correctness.py --gfx ${arch}"""
}

def runDispatcherCorrectnessTests(String arch, String compiler) {
    def budget = 64
    def execute_cmd = _dispatcherCorrectnessBaseCmd(arch, compiler, dispatcherSweepDtypesFor(arch), budget)
    // The grouped/multi_d/multi_abd tests are the bridge-level companions to the
    // --variant sweeps below: the sweep exercises the search space, they exercise
    // the ctypes bridge. They were registered in ctest but never invoked from
    // here. All three are wrapped with run_ok: multi_d is script-style and exits
    // 77 on a clean skip (a bare 77 would break the && chain), and grouped_gemm /
    // multi_abd are unittest-based but still need run_ok to guard against exit 1
    // from environment failures (bad import, setUpClass error) that would kill the
    // rest of the chain without running the quant operators.
    //
    // rowcolquant and tensorquant sit here rather than in the gfx950 block
    // because, unlike the other quant ops, both support gfx942 as well --
    // _SUPPORTED_ARCHES is ("gfx942", "gfx950") and their _fp8_uses_ocp mirrors
    // the FNUZ/OCP split instead of assuming OCP. Their bridges landed in #10010.
    dispatcherGemmVariantsFor(arch).each { variant ->
        execute_cmd += " && \\\n        " + dispatcherVariantCmd(arch, variant)
    }
    // Stream-K has its own registry-level driver test; its defaults are the
    // full 4x4 matrix (48 driver compiles / 96 GPU runs), so CI pins one
    // dtype/layout. Note it takes --arch, not --gfx.
    //
    // test_streamk_gpu_correctness.py is the bridge-level companion: the
    // shared sweep above only ever builds the atomic reduction strategy
    // (default_ci_config.json has no streamk_config, so expand_sweep falls
    // back to ["atomic"]), leaving linear/tree unverified through ctypes.
    // It takes --gfx and self-gates via SUPPORTED_ARCHS, now (gfx942, gfx950).
    //
    // Both are keyed off the variant list rather than a hardcoded arch == "gfx942"
    // branch, so the sweep and its companions can never disagree about which
    // archs run Stream-K. test_streamk_registry.py has no arch allow-list of its
    // own, which is precisely why it needs the gate here.
    if (dispatcherGemmVariantsFor(arch).contains("stream_k")) {
        execute_cmd += """ && \
        run_ok python3 ../dispatcher/tests/test_streamk_registry.py --arch ${arch} --datatypes fp16 --layouts rcr && \
        run_ok python3 ../dispatcher/tests/test_streamk_gpu_correctness.py --gfx ${arch}"""
    }
    // bquant stays gfx950-only, but no longer for the original reason: its config
    // builders used to hardcode the gfx950 warp_tile_k (128), which on gfx942 took
    // the other branch of CK_GFX950_SUPPORT and produced a kernel that built, ran,
    // and returned zeros. grouped_gemm_bquant_utils is arch-aware now
    // (_fp8_warp_tile_k / _preshuffleb_warp_tile_k), so the gate is held only
    // pending one validating run on gfx942 -- not by a known defect. Flipping it
    // means widening SUPPORTED_ARCHS in test_bquant_gpu_correctness.py in the same
    // change; the two must not drift apart.
    // This is why the lane fans out to a gfx950 node as well as gfx942 -- see the
    // stage comment in the Jenkinsfile.
    //
    // mx_gemm is gfx950 for a harder reason: the scale-MFMA builtins
    // (__builtin_amdgcn_mfma_scale_f32_*_f8f6f4) do not exist in the gfx942 ISA,
    // so it fails at compile time rather than silently. It also has no
    // expand_sweep -- mx_gemm_utils exposes only default_fp8_config() /
    // default_fp4_config() -- so it cannot join the --variant sweep above and
    // instead runs the two-config smoke test merged in #10132. That test is
    // unittest-based and self-gates to gfx950, so it takes no --gfx. It is still
    // wrapped with run_ok -- see the NOTE below for why every test in this chain is.
    //
    // test_gemm_bquant_gpu_correctness.py (single GEMM, gemm_bquant_utils) is
    // gated here for the same reason as its grouped counterpart on the line
    // above: gemm_bquant_utils pins _NAME_ONLY_GFX_ARCH = "gfx950" and its
    // _MX_VARIANTS hard-require gfx950. The two gates must move together.
    if (arch == "gfx950") {
        execute_cmd += """ && \
        run_ok python3 ../dispatcher/tests/test_bquant_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_gemm_bquant_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_mx_gemm_gpu_correctness.py"""
    }
    // aquant runs on both archs. Its non-preshuffleaq builders use standard fp8
    // MFMA (warp_tile_k=32), present on gfx942. _preshuffleaq_warp_tile_k() is
    // now arch-aware (128 gfx950, 64 gfx942), and the test's preshuffleaq cases
    // are gated behind PRESHUFFLEAQ_SUPPORTED_ARCHS pending one CI run on gfx942.
    execute_cmd += """ && \
        run_ok python3 ../dispatcher/tests/test_aquant_gpu_correctness.py --gfx ${arch}"""
    // abquant runs on both archs. Its Python layer was already arch-aware --
    // _eightwaves_warp_tile_k / _preshuffleb_warp_tile_k carry correct gfx942
    // branches -- and its compv3 pipeline uses standard fp8 MFMA that gfx942
    // has; only the test's self-gate and its OCP-hardcoded host codec kept it
    // off gfx942. Both are fixed, so this goes outside the arch block. The test
    // still skips its eightwaves case on gfx942 (EIGHTWAVES_SUPPORTED_ARCHS)
    // pending one green run, and reports that as a per-case SKIP, not a 77.
    execute_cmd += """ && \
        run_ok python3 ../dispatcher/tests/test_abquant_gpu_correctness.py --gfx ${arch}"""
    // The single-GEMM aquant/abquant bridges (gemm_aquant_utils,
    // gemm_abquant_utils -- distinct from the grouped_gemm_* ones above) both
    // list gfx942 in _SUPPORTED_ARCHS, so they run on both arches too. Their
    // fp8 host codec goes through dispatcher_common.fp8_uses_ocp rather than a
    // local copy, so the FNUZ/OCP split follows the compiled arch.
    execute_cmd += """ && \
        run_ok python3 ../dispatcher/tests/test_gemm_aquant_gpu_correctness.py --gfx ${arch} && \
        run_ok python3 ../dispatcher/tests/test_gemm_abquant_gpu_correctness.py --gfx ${arch}"""
    // NOTE: run_ok is applied to every script-style test AND every unittest-based
    // test above. Unittest-based tests exit 0 on an internal skipTest, but a bad
    // import or setUpClass crash still exits 1, which would break the && chain and
    // silently drop every subsequent operator. run_ok costs nothing and makes the
    // chain resilient to environment failures regardless of test style.
    try {
        buildAndTest(setup_args: "NO_CK_BUILD", build_type: 'Release', execute_cmd: execute_cmd)
    } finally {
        // finally, not a trailing call: a red lane is exactly when the per-kernel
        // JSON is worth having, and buildAndTest throws on failure.
        // Glob, not one name: each variant writes its own dispatcher_<v>_*.json.
        archiveArchResults(arch, "dispatcher_*_results.json")
    }
}

// Orchestrate correctness and perf dispatcher lanes in parallel.
// Called from the Jenkinsfile as a scripted step to keep the declarative
// pipeline method small enough to avoid the JVM 64KB method-size limit.
//
// rocmnode is passed in rather than called directly: it is defined in the
// Jenkinsfile (`def rocmnode(name)`), and a vars/ script does not inherit
// Jenkinsfile-local methods, so calling it here throws MissingMethodException
// before runOnHealthyNode is ever reached. Same convention as
// the caller
// passes `this.&rocmnode`.
def runDispatcherTests(def rocmnode, boolean runCorrectness, boolean runPerf, String compiler) {
    def branches = [:]
    if (runCorrectness) {
        branches["DISPATCHER_CORRECTNESS gfx942"] = {
            runOnHealthyNode(rocmnode("gfx942")) {
                deleteDir()
                runDispatcherCorrectnessTests("gfx942", compiler)
                cleanWs()
            }
        }
        branches["DISPATCHER_CORRECTNESS gfx950"] = {
            runOnHealthyNode(rocmnode("gfx950")) {
                deleteDir()
                runDispatcherCorrectnessTests("gfx950", compiler)
                cleanWs()
            }
        }
    }
    if (runPerf) {
        branches["DISPATCHER_PERF gfx942"] = {
            runOnHealthyNode(rocmnode("gfx942")) {
                deleteDir()
                runDispatcherPerfTests(compiler, "gfx942")
                cleanWs()
            }
        }
        branches["DISPATCHER_PERF gfx950"] = {
            runOnHealthyNode(rocmnode("gfx950")) {
                deleteDir()
                runDispatcherPerfTests(compiler, "gfx950")
                cleanWs()
            }
        }
    }
    if (branches) {
        // `parallelsAlwaysFailFast()` in the Jenkinsfile options block only
        // applies to declarative parallel, so set failFast explicitly here.
        branches['failFast'] = true
        parallel branches
    }
}

def runBuildCKAndTests(String arch) {
    def gpuTarget
    def extraSetupArgs = ""
    def execute_cmd = ""
    def extraBuildArgs = [:]

    switch (arch) {
        case "gfx90a":
            gpuTarget = "gfx90a"
            execute_cmd = build_client_examples(gpuTarget)
            break
        case "gfx1250":
            gpuTarget = "gfx1250"
            extraSetupArgs = " -DDISABLE_DL_KERNELS=\"ON\""
            extraBuildArgs = [docker_name: "${env.CK_DOCKERHUB}:ck_ub24.04_gfx1250_ffm"]
            break
        case "gfx10-1-generic":
        case "gfx10-3-generic":
        case "gfx11-generic":
        case "gfx12-generic":
            gpuTarget = arch
            execute_cmd = build_client_examples(gpuTarget)
            break
        default:
            gpuTarget = arch
            execute_cmd = build_client_examples(gpuTarget)
    }

    def setup_args = """ -DCMAKE_INSTALL_PREFIX=../install -DGPU_TARGETS="${gpuTarget}"${extraSetupArgs} """
    def buildArgs = [setup_args: setup_args, config_targets: "install", build_type: 'Release', prefixpath: '/usr/local', is_main_build: true]
    if (execute_cmd) {
        buildArgs.execute_cmd = execute_cmd
    }
    buildArgs.putAll(extraBuildArgs)
    buildAndTest(buildArgs)
}

def runBuildInstancesOnly(String compiler) {
    buildAndTest(
        setup_args: "NO_CK_BUILD",
        build_cmd: "",
        build_type: 'Release',
        execute_cmd: """
            cmake -G Ninja -D CMAKE_PREFIX_PATH=/opt/rocm \
                -DCMAKE_CXX_COMPILER="${compiler}" \
                -DCMAKE_HIP_COMPILER="${compiler}" \
                -DGPU_ARCHS="gfx908;gfx90a;gfx942;gfx950;gfx10-3-generic;gfx11-generic;gfx12-generic" \
                -D CMAKE_BUILD_TYPE=Release .. && ninja -j${nthreads()}"""
    )
}
