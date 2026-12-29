#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#
# Aevom Test Runner
# Runs every Python pytest suite inside the container image that ships its deps.
#
#   backend  -> backend image  (api/tests, api/tools/tests, api/training/tests)
#   rdkit    -> rdkit image    (services/rdkit/tests)
#   vina     -> vina image     (services/vina/tests)
#   pyexec   -> pyexec image   (services/pyexec/tests)
#   admet    -> admet image    (services/admet/tests)
#   retrosynth -> retrosynth image (services/retrosynth/tests; route interpretation,
#                               no model download needed)
#   plip     -> plip image     (services/plip/tests)
#   md       -> md image       (services/md/tests, OpenMM on the CPU platform)
#   md-gpu   -> md-gpu image   (services/md/tests/test_cupotential.py; needs a GPU,
#                               so it runs only when named, not by default)
#   storage  -> backend image + SeaweedFS (api/storage/tests, the S3 blob backend)
#   training -> aevom-training image (training/tests, NeMo-Gym suite)
#
# The training suite runs only when aevom-training:latest is available locally
# (or pullable with --pull); otherwise it is reported as skipped. That image is
# built separately via training/slurm/container/build_from_source.sh.
#
# Usage:
#   scripts/run-tests.sh                        # run all available suites
#   scripts/run-tests.sh backend                # run a single suite
#   scripts/run-tests.sh vina pyexec            # run a subset
#   scripts/run-tests.sh --no-build rdkit vina  # run against pre-built images (CI)
#   scripts/run-tests.sh --pull                 # docker pull aevom-training before training suite
#   scripts/run-tests.sh --pull training        # pull + run only the training suite

set -uo pipefail

# Colors (disabled when not a TTY)
if [ -t 1 ]; then
    RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
else
    RED=''; GREEN=''; YELLOW=''; BLUE=''; NC=''
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

COMPOSE_FILE="docker-compose.test.yml"
TRAINING_IMAGE="${AEVOM_TRAINING_IMAGE:-aevom-training:latest}"

# Auto-detect Docker Compose command (plugin vs standalone), mirroring the Makefile.
if docker compose version >/dev/null 2>&1; then
    COMPOSE=(docker compose)
elif command -v docker-compose >/dev/null 2>&1; then
    COMPOSE=(docker-compose)
else
    echo -e "${RED}ERROR: Docker Compose is not available.${NC}" >&2
    exit 1
fi
DC=("${COMPOSE[@]}" -f "$COMPOSE_FILE")

# Version for the backend build arg (single source of truth: git tags).
export VERSION="${VERSION:-$(git describe --tags --always 2>/dev/null || echo "0.0.0-dev")}"

# Honor HOST_PROJECT_PATH from .env when not already exported in the shell.
if [ -z "${HOST_PROJECT_PATH:-}" ] && [ -f "$REPO_ROOT/.env" ]; then
    from_env="$(sed -n 's/^[[:space:]]*HOST_PROJECT_PATH[[:space:]]*=[[:space:]]*\([^#]*\).*/\1/p' \
        "$REPO_ROOT/.env" | tail -1 | sed -e 's/[[:space:]]*$//' -e 's/^["'\'']//' -e 's/["'\'']$//')"
    [ -n "$from_env" ] && HOST_PROJECT_PATH="$from_env"
fi
export HOST_PROJECT_PATH="${HOST_PROJECT_PATH:-$REPO_ROOT}"

PULL_TRAINING=false
NO_BUILD=false
SUITES=()
for arg in "$@"; do
    case "$arg" in
        --pull) PULL_TRAINING=true ;;
        --no-build) NO_BUILD=true ;;
        backend|rdkit|vina|pyexec|admet|retrosynth|plip|md|md-gpu|gnina|gnina-gpu|storage|training) SUITES+=("$arg") ;;
        -h|--help)
            sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown argument: $arg${NC}" >&2
            echo "Valid suites: backend rdkit vina pyexec admet retrosynth plip md md-gpu gnina gnina-gpu storage training (flags: --pull --no-build)" >&2
            exit 2
            ;;
    esac
done

# Default: run every suite.
if [ "${#SUITES[@]}" -eq 0 ]; then
    SUITES=(backend rdkit vina pyexec admet retrosynth plip md gnina storage training)
fi

want() {
    local target="$1"
    for s in "${SUITES[@]}"; do
        [ "$s" = "$target" ] && return 0
    done
    return 1
}

# ---------------------------------------------------------------------------
# Stage bind-mount sources when the Docker daemon cannot see HOST_PROJECT_PATH
# (e.g., GitLab CI runners sharing the host Docker socket, or a devcontainer
# without HOST_PROJECT_PATH in .env). Same pattern as evals/scripts/run_suite.sh.
# ---------------------------------------------------------------------------
daemon_can_see() {
    docker run --rm -v "$1:/probe:ro" --entrypoint /bin/sh alpine:3 \
        -c 'test -f /probe/prompts.md' >/dev/null 2>&1
}

STAGING=""
cleanup_staging() {
    [ -n "$STAGING" ] || return 0
    docker run --rm -v "$(dirname "$STAGING"):/parent" --entrypoint /bin/sh alpine:3 \
        -c "rm -rf '/parent/$(basename "$STAGING")'" >/dev/null 2>&1 || true
}
trap cleanup_staging EXIT INT TERM

if ! daemon_can_see "$HOST_PROJECT_PATH"; then
    STAGING="/tmp/aevom-test-${CI_JOB_ID:-$$}"
    echo -e "${BLUE}Docker daemon cannot see $HOST_PROJECT_PATH; staging mount sources to $STAGING...${NC}"
    cleanup_staging

    STAGE_PATHS=(prompts.md)
    if want backend; then
        STAGE_PATHS+=(
            backend/api backend/skills backend/library-skills
            deploy docker-compose.yml docker-compose.eval.yml
            docker-compose.dev.yml Makefile
        )
    fi
    want storage && STAGE_PATHS+=(backend/api deploy/dev/seaweedfs-s3.json)
    want rdkit && STAGE_PATHS+=(services/rdkit)
    want vina && STAGE_PATHS+=(services/vina)
    want pyexec && STAGE_PATHS+=(services/pyexec backend/api)
    want admet && STAGE_PATHS+=(services/admet)
    want retrosynth && STAGE_PATHS+=(services/retrosynth)
    want plip && STAGE_PATHS+=(services/plip)
    (want md || want md-gpu) && STAGE_PATHS+=(services/md)
    (want gnina || want gnina-gpu) && STAGE_PATHS+=(services/gnina)
    want training && STAGE_PATHS+=(backend training services pytest.ini)

    if ! tar -c "${STAGE_PATHS[@]}" | docker run -i --rm -v "$STAGING:/dst" alpine:3 tar -x -C /dst; then
        echo -e "${RED}ERROR: failed to stage test mount sources to $STAGING.${NC}" >&2
        exit 1
    fi
    export HOST_PROJECT_PATH="$STAGING"
fi

# True when the training image's conformer worker was built from the repo's
# current pins. The label is set by the build scripts; images built without it
# are checked against the build-info.json inside the worker prefix.
training_worker_current() {
    local want got cid
    want="$(services/vina/conformer_worker/pins_sha.sh)"
    got="$(docker image inspect --format '{{ index .Config.Labels "aevom.conformer_worker.pins_sha" }}' "$TRAINING_IMAGE" 2>/dev/null)"
    if [ -z "$got" ] || [ "$got" = "unset" ] || [ "$got" = "<no value>" ]; then
        cid="$(docker create "$TRAINING_IMAGE" 2>/dev/null)" || return 1
        got="$(docker cp "$cid:/opt/aevom-conformer-worker/share/aevom-conformer-worker/build-info.json" - 2>/dev/null \
            | tar -xO 2>/dev/null \
            | python3 -c 'import json,sys; print(json.load(sys.stdin)["pins_sha256"])' 2>/dev/null)"
        docker rm "$cid" >/dev/null 2>&1
    fi
    [ "$got" = "$want" ]
}

# Results tracking
declare -a RESULT_NAMES=()
declare -a RESULT_STATUS=()
record() { RESULT_NAMES+=("$1"); RESULT_STATUS+=("$2"); }

run_suite() {
    local name="$1" service="$2"
    echo ""
    echo -e "${BLUE}=== ${name} tests ===${NC}"
    if "${DC[@]}" run --rm --no-deps "$service"; then
        record "$name" "PASS"
    else
        record "$name" "FAIL"
    fi
}

# ---------------------------------------------------------------------------
# Build lightweight test images once (rdkit first -- pyexec builds FROM it).
# Skipped when --no-build is passed (CI pre-deploy verification against registry
# images pinned via AEVOM_*_IMAGE).
# ---------------------------------------------------------------------------
if [ "$NO_BUILD" = false ]; then
    BUILD_SERVICES=()
    want backend && BUILD_SERVICES+=("backend-tests")
    want vina && BUILD_SERVICES+=("vina-tests")
    want pyexec && BUILD_SERVICES+=("pyexec-tests")
    want admet && BUILD_SERVICES+=("admet-tests")
    want retrosynth && BUILD_SERVICES+=("retrosynth-tests")
    want plip && BUILD_SERVICES+=("plip-tests")
    want md && BUILD_SERVICES+=("md-tests")
    want md-gpu && BUILD_SERVICES+=("md-gpu-tests")
    want gnina && BUILD_SERVICES+=("gnina-tests")
    want gnina-gpu && BUILD_SERVICES+=("gnina-gpu-tests")
    want storage && BUILD_SERVICES+=("storage-tests")

    if want pyexec || want rdkit; then
        echo -e "${BLUE}Building rdkit base image (aevom-rdkit:latest)...${NC}"
        if ! "${DC[@]}" build rdkit; then
            echo -e "${RED}ERROR: failed to build rdkit base image.${NC}" >&2
            exit 1
        fi
    fi

    if [ "${#BUILD_SERVICES[@]}" -gt 0 ]; then
        echo -e "${BLUE}Building test images: ${BUILD_SERVICES[*]}...${NC}"
        if ! "${DC[@]}" build "${BUILD_SERVICES[@]}"; then
            echo -e "${RED}ERROR: failed to build test images.${NC}" >&2
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Run suites
# ---------------------------------------------------------------------------
want backend && run_suite "backend" "backend-tests"
want rdkit && run_suite "rdkit" "rdkit-tests"
want vina && run_suite "vina" "vina-tests"
want pyexec && run_suite "pyexec" "pyexec-tests"
want admet && run_suite "admet" "admet-tests"
want retrosynth && run_suite "retrosynth" "retrosynth-tests"
want plip && run_suite "plip" "plip-tests"
want md && run_suite "md" "md-tests"
want md-gpu && run_suite "md-gpu" "md-gpu-tests"
want gnina && run_suite "gnina" "gnina-tests"
want gnina-gpu && run_suite "gnina-gpu" "gnina-gpu-tests"

# The storage suite needs its SeaweedFS dependency, so it runs with deps and
# then removes that container.
if want storage; then
    echo ""
    echo -e "${BLUE}=== storage tests ===${NC}"
    if "${DC[@]}" run --rm storage-tests; then
        record "storage" "PASS"
    else
        record "storage" "FAIL"
    fi
    "${DC[@]}" rm -sfv storage-s3 >/dev/null 2>&1 || true
fi

if want training; then
    if [ "$PULL_TRAINING" = true ]; then
        echo -e "${BLUE}Pulling ${TRAINING_IMAGE}...${NC}"
        docker pull "$TRAINING_IMAGE" >/dev/null 2>&1 || \
            echo -e "${YELLOW}WARNING: could not pull ${TRAINING_IMAGE}.${NC}" >&2
    fi
    if docker image inspect "$TRAINING_IMAGE" >/dev/null 2>&1; then
        if ! training_worker_current; then
            echo ""
            echo -e "${RED}=== training tests ===${NC}"
            echo -e "${RED}STALE: ${TRAINING_IMAGE} has a conformer worker built from different pins than${NC}"
            echo -e "${RED}  services/vina/conformer_worker/ (or none). Rebuild it with${NC}"
            echo -e "${RED}  training/slurm/container/build_from_source.sh.${NC}"
            record "training" "FAIL"
        else
            run_suite "training" "training-tests"
        fi
    else
        echo ""
        echo -e "${YELLOW}=== training tests ===${NC}"
        echo -e "${YELLOW}SKIPPED: ${TRAINING_IMAGE} not available.${NC}"
        echo -e "${YELLOW}  Build it with training/slurm/container/build_from_source.sh,${NC}"
        echo -e "${YELLOW}  or re-run with --pull to fetch it from the registry.${NC}"
        record "training" "SKIP"
    fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo -e "${BLUE}========== Test Summary ==========${NC}"
FAILED=0
for i in "${!RESULT_NAMES[@]}"; do
    name="${RESULT_NAMES[$i]}"; status="${RESULT_STATUS[$i]}"
    case "$status" in
        PASS) echo -e "  ${GREEN}PASS${NC}  ${name}" ;;
        FAIL) echo -e "  ${RED}FAIL${NC}  ${name}"; FAILED=1 ;;
        SKIP) echo -e "  ${YELLOW}SKIP${NC}  ${name}" ;;
    esac
done
echo -e "${BLUE}==================================${NC}"

if [ "$FAILED" -ne 0 ]; then
    echo -e "${RED}Some test suites failed.${NC}"
    exit 1
fi
echo -e "${GREEN}All run test suites passed.${NC}"
exit 0
