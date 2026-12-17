#!/bin/sh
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

# Render checks for the md and s3 parts of the chart: GPU scheduling, probes,
# the object-store modes, and which pods hold the S3 credentials. Needs helm and
# yq (v4); CI runs it in chart-lint (alpine/k8s). Locally:
#   docker run --rm -v "$PWD:/repo" -w /repo --entrypoint sh alpine/k8s:1.30.2 deploy/helm/tests/render_checks.sh

set -u
CHART=${CHART:-deploy/helm/aevom}
PROD="-f $CHART/values-production.yaml"
OSS="--set image.registry=example.invalid/aevom"
S3_ON="--set s3.enabled=true --set config.AEVOM_BLOB_BACKEND=s3 --set config.AEVOM_S3_ENDPOINT=http://s3:8333 --set config.AEVOM_S3_BUCKET=b"
failures=0

render() { helm template aevom "$CHART" "$@" 2>&1; }
pass() { echo "ok   $1"; }
fail() { echo "FAIL $1"; failures=$((failures + 1)); }
expect() {  # expect <description> <actual> <expected>
  if [ "$2" = "$3" ]; then pass "$1"; else fail "$1: got '$2', want '$3'"; fi
}
q() {  # q <yq expression>, on $OUT
  printf '%s\n' "$OUT" | yq ea "$1" - 2>/dev/null
}

# --- production: md on the GPU node, the bundled store ------------------------
OUT=$(render $PROD)
MD='select(.kind == "Deployment" and .metadata.name == "md")'
expect "prod md image is md-gpu" "$(q "$MD | .spec.template.spec.containers[0].image" | sed 's#.*/##; s#:.*##')" "md-gpu"
expect "prod md requests one GPU" "$(q "$MD | .spec.template.spec.containers[0].resources.limits[\"nvidia.com/gpu\"]")" "1"
expect "prod md uses the nvidia runtime" "$(q "$MD | .spec.template.spec.runtimeClassName")" "nvidia"
expect "prod md selects GPU nodes" "$(q "$MD | .spec.template.spec.nodeSelector[\"nvidia.com/gpu.present\"]")" "true"
expect "prod md tolerates the GPU taint" "$(q "$MD | .spec.template.spec.tolerations[0].key")" "nvidia.com/gpu"
expect "prod md is one replica" "$(q "$MD | .spec.replicas")" "1"
expect "prod md recreates rather than rolls" "$(q "$MD | .spec.strategy.type")" "Recreate"
expect "prod md startup probe allows 5 min" "$(q "$MD | .spec.template.spec.containers[0].startupProbe.failureThreshold * .spec.template.spec.containers[0].startupProbe.periodSeconds")" "300"
expect "prod md liveness is slack" "$(q "$MD | .spec.template.spec.containers[0].livenessProbe.failureThreshold")" "10"
expect "prod md work dir is an emptyDir" "$(q "$MD | .spec.template.spec.volumes[] | select(.name == \"work\") | .emptyDir.sizeLimit")" "100Gi"
expect "prod md has no HPA" "$(q 'select(.kind == "HorizontalPodAutoscaler" and .spec.scaleTargetRef.name == "md") | .metadata.name')" ""
expect "prod config names md" "$(q 'select(.kind == "ConfigMap" and .metadata.name == "aevom-config") | .data.MD_SERVICE_URL')" "http://md:8000"
expect "prod s3 runs bundled" "$(q 'select(.kind == "Deployment" and .metadata.name == "s3") | .metadata.name')" "s3"
expect "prod s3 has its volume" "$(q 'select(.kind == "PersistentVolumeClaim" and .metadata.name == "s3-data") | .spec.resources.requests.storage')" "80Gi"
expect "prod uses the operator's Secret, not a generated one" "$(q 'select(.kind == "Secret" and .metadata.name == "aevom-s3") | .metadata.name')" ""
# By default only the api reads the S3 credentials (the s3 server mounts its
# identity file, md writes through presigned URLs, and the default pre-upgrade
# hook migrates schema without touching S3).
expect "S3 credentials go to the api only by default" \
  "$(q '[select(.kind == "Deployment" or .kind == "Job") | select(.spec.template.spec.containers[].env[]?.name == "AEVOM_S3_SECRET_KEY") | .metadata.name] | unique | join(",")')" \
  "aevom-api"
expect "md gets no S3 credentials" "$(q "$MD | .spec.template.spec.containers[0].env[] | select(.name == \"AEVOM_S3_SECRET_KEY\") | .name")" ""
# The namespace-only NetworkPolicy selects every pod but the api, md and s3 included.
expect "NetworkPolicy covers all but the api" "$(q 'select(.kind == "NetworkPolicy" and .metadata.name == "aevom-namespace-only") | .spec.podSelector.matchExpressions[0].values | join(",")')" "aevom-api"

# --- defaults: no md, no store, and the MD off switch -------------------------
OUT=$(render $OSS)
expect "default renders no md" "$(q 'select(.metadata.name == "md") | .kind' | sort -u | tr '\n' ' ')" ""
expect "default renders no s3" "$(q 'select(.metadata.name == "s3") | .kind' | sort -u | tr '\n' ' ')" ""
expect "md off blanks MD_SERVICE_URL on the api" "$(q 'select(.kind == "Deployment" and .metadata.name == "aevom-api") | .spec.template.spec.containers[0].env[] | select(.name == "MD_SERVICE_URL") | .value')" ""
expect "md off: the variable is set, empty" "$(q '[select(.kind == "Deployment" and .metadata.name == "aevom-api") | .spec.template.spec.containers[0].env[] | select(.name == "MD_SERVICE_URL")] | length')" "1"
OUT=$(render $PROD --set md.enabled=false)
expect "md.enabled=false switches MD off in production" "$(q '[select(.kind == "Deployment" and .metadata.name == "aevom-api") | .spec.template.spec.containers[0].env[] | select(.name == "MD_SERVICE_URL")] | .[0].value')" ""

# --- md on CPU ----------------------------------------------------------------
OUT=$(render $OSS --set md.enabled=true --set config.MD_SERVICE_URL=http://md:8000)
MD_CPU="$MD"
expect "md without a GPU uses the md image" "$(q "$MD_CPU | .spec.template.spec.containers[0].image" | sed 's#.*/##; s#:.*##')" "md"
expect "md without a GPU requests none" "$(q "$MD_CPU | .spec.template.spec.containers[0].resources.limits[\"nvidia.com/gpu\"]")" "null"
expect "md without a GPU has no node selector" "$(q "$MD_CPU | .spec.template.spec.nodeSelector")" "null"
OUT=$(render $OSS --set md.enabled=true)
case "$OUT" in *"config.MD_SERVICE_URL is not set"*) pass "md without MD_SERVICE_URL fails the render" ;; *) fail "md without MD_SERVICE_URL rendered" ;; esac

# --- the store's modes ----------------------------------------------------------
OUT=$(render $OSS $S3_ON)
SECRET='select(.kind == "Secret" and .metadata.name == "aevom-s3")'
expect "bundled without existingSecret generates aevom-s3" "$(q "$SECRET | .metadata.name")" "aevom-s3"
expect "the generated Secret is a hook before the reset job" "$(q "$SECRET | .metadata.annotations[\"helm.sh/hook-weight\"]")" "-10"
expect "the generated Secret holds the SeaweedFS identity" "$(q "$SECRET | .stringData[\"s3.json\"] | test(\"accessKey\")")" "true"
OUT=$(render $OSS $S3_ON --set s3.mode=external --set s3.existingSecret=ext --set config.AEVOM_S3_ENDPOINT=https://s3.example.com)
expect "external renders no server" "$(q 'select(.kind == "Deployment" and .metadata.name == "s3") | .metadata.name')" ""
expect "external renders no volume" "$(q 'select(.kind == "PersistentVolumeClaim" and .metadata.name == "s3-data") | .metadata.name')" ""
expect "external credentials come from existingSecret" "$(q 'select(.kind == "Deployment" and .metadata.name == "aevom-api") | .spec.template.spec.containers[0].env[] | select(.name == "AEVOM_S3_SECRET_KEY") | .valueFrom.secretKeyRef.name')" "ext"
OUT=$(render $OSS $S3_ON --set s3.mode=external)
case "$OUT" in *"needs s3.existingSecret"*) pass "external without existingSecret fails the render" ;; *) fail "external without existingSecret rendered" ;; esac
OUT=$(render $OSS --set s3.enabled=true)
case "$OUT" in *'AEVOM_BLOB_BACKEND is not "s3"'*) pass "s3 without AEVOM_BLOB_BACKEND fails the render" ;; *) fail "s3 without AEVOM_BLOB_BACKEND rendered" ;; esac

# --- vina keeps rendering through the shared GPU helpers ---------------------------
OUT=$(render $PROD)
VINA='select(.kind == "Deployment" and .metadata.name == "vina")'
expect "prod vina still requests one GPU" "$(q "$VINA | .spec.template.spec.containers[0].resources.limits[\"nvidia.com/gpu\"]")" "1"
expect "prod vina still on the GPU node" "$(q "$VINA | .spec.template.spec.nodeSelector[\"nvidia.com/gpu.present\"]")" "true"

# --- gnina on the 4th L40S GPU, plus CPU mode and off-switch -----------------------
GNINA='select(.kind == "Deployment" and .metadata.name == "gnina")'
expect "prod gnina image is gnina-gpu" "$(q "$GNINA | .spec.template.spec.containers[0].image" | sed 's#.*/##; s#:.*##')" "gnina-gpu"
expect "prod gnina requests one GPU" "$(q "$GNINA | .spec.template.spec.containers[0].resources.limits[\"nvidia.com/gpu\"]")" "1"
expect "prod gnina uses the nvidia runtime" "$(q "$GNINA | .spec.template.spec.runtimeClassName")" "nvidia"
expect "prod gnina selects GPU nodes" "$(q "$GNINA | .spec.template.spec.nodeSelector[\"nvidia.com/gpu.present\"]")" "true"
expect "prod gnina recreates rather than rolls" "$(q "$GNINA | .spec.strategy.type")" "Recreate"
expect "prod config names gnina" "$(q 'select(.kind == "ConfigMap" and .metadata.name == "aevom-config") | .data.GNINA_SERVICE_URL')" "http://gnina:8000"
OUT=$(render $OSS)
expect "default renders no gnina" "$(q 'select(.metadata.name == "gnina") | .kind' | sort -u | tr '\n' ' ')" ""
expect "gnina off blanks GNINA_SERVICE_URL on the api" "$(q 'select(.kind == "Deployment" and .metadata.name == "aevom-api") | .spec.template.spec.containers[0].env[] | select(.name == "GNINA_SERVICE_URL") | .value')" ""
OUT=$(render $PROD --set gnina.enabled=false)
expect "gnina.enabled=false switches GNINA off in production" "$(q '[select(.kind == "Deployment" and .metadata.name == "aevom-api") | .spec.template.spec.containers[0].env[] | select(.name == "GNINA_SERVICE_URL")] | .[0].value')" ""
OUT=$(render $OSS --set gnina.enabled=true --set config.GNINA_SERVICE_URL=http://gnina:8000)
expect "gnina without a GPU uses the gnina image" "$(q "$GNINA | .spec.template.spec.containers[0].image" | sed 's#.*/##; s#:.*##')" "gnina"
expect "gnina without a GPU requests none" "$(q "$GNINA | .spec.template.spec.containers[0].resources.limits[\"nvidia.com/gpu\"]")" "null"
OUT=$(render $OSS --set gnina.enabled=true)
case "$OUT" in *"config.GNINA_SERVICE_URL is not set"*) pass "gnina without GNINA_SERVICE_URL fails the render" ;; *) fail "gnina without GNINA_SERVICE_URL rendered" ;; esac

# --- admet CPU default + opt-in GPU deployment mode --------------------------------
OUT=$(render $PROD)
ADMET='select(.kind == "Deployment" and .metadata.name == "admet")'
expect "prod admet stays CPU by default" "$(q "$ADMET | .spec.template.spec.containers[0].image" | sed 's#.*/##; s#:.*##')" "admet"
expect "prod admet requests no GPU by default" "$(q "$ADMET | .spec.template.spec.containers[0].resources.limits[\"nvidia.com/gpu\"]")" "null"
OUT=$(render $OSS --set admet.gpu.enabled=true)
expect "admet GPU override uses admet-gpu image" "$(q "$ADMET | .spec.template.spec.containers[0].image" | sed 's#.*/##; s#:.*##')" "admet-gpu"
expect "admet GPU override requests one GPU" "$(q "$ADMET | .spec.template.spec.containers[0].resources.limits[\"nvidia.com/gpu\"]")" "1"
OUT=$(render $PROD)

# --- pre-upgrade Alembic migration hook job (and opt-in reset) ---------------------
MIGRATE_JOB='select(.kind == "Job" and .metadata.name == "aevom-db-migrate")'
expect "default hook job is a pre-upgrade hook" "$(q "$MIGRATE_JOB | .metadata.annotations[\"helm.sh/hook\"]")" "pre-upgrade"
expect "default hook job runs python -m api.db.migrate" "$(q "$MIGRATE_JOB | .spec.template.spec.containers[0].command | join(\" \")")" "python -m api.db.migrate"
expect "default hook job receives DATABASE_URL" "$(q "$MIGRATE_JOB | .spec.template.spec.containers[0].env[] | select(.name == \"DATABASE_URL\") | .name")" "DATABASE_URL"
expect "default render does not include destructive reset job" "$(q 'select(.kind == "Job" and .metadata.name == "aevom-reset-session-data") | .metadata.name')" ""

OUT=$(render $PROD --set api.resetSessionDataOnUpgrade=true)
RESET_JOB='select(.kind == "Job" and .metadata.name == "aevom-reset-session-data")'
expect "opt-in reset job is a pre-upgrade hook" "$(q "$RESET_JOB | .metadata.annotations[\"helm.sh/hook\"]")" "pre-upgrade"
expect "opt-in reset job runs python -m api.db.reset" "$(q "$RESET_JOB | .spec.template.spec.containers[0].command | join(\" \")")" "python -m api.db.reset"
expect "opt-in reset job receives DATABASE_URL" "$(q "$RESET_JOB | .spec.template.spec.containers[0].env[] | select(.name == \"DATABASE_URL\") | .name")" "DATABASE_URL"
expect "S3 credentials go to the api and the opt-in reset job only" \
  "$(q '[select(.kind == "Deployment" or .kind == "Job") | select(.spec.template.spec.containers[].env[]?.name == "AEVOM_S3_SECRET_KEY") | .metadata.name] | unique | join(",")')" \
  "aevom-api,aevom-reset-session-data"

if [ "$failures" -gt 0 ]; then
  echo "$failures render check(s) failed"
  exit 1
fi
echo "All render checks passed."
