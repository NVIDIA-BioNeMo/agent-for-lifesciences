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

# OpenMM molecular dynamics service
#
# Build options:
#   CPU-only:    docker build --target cpu-final -t aevom-md .
#   GPU-enabled: docker build --target gpu-final -t aevom-md-gpu .
#
# conda-forge OpenMM always ships its CUDA and OpenCL platforms, so both
# targets share one environment. The CPU image simply never sees a GPU and
# OpenMM falls back to its CPU platform, which the service reports as a warning.
# The GPU image adds CUDA forward-compatibility libraries. On x86-64 it also
# installs cuPotential; ARM uses stock OpenMM on CUDA.

ARG TARGETARCH

# CUDA 13.4's user-mode driver, for hosts whose kernel driver predates R615.
FROM nvidia/cuda:13.4.3-base-ubuntu24.04 AS cuda-compat

FROM mambaorg/micromamba:2.10.0 AS md-env

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml \
    && micromamba clean --all --yes --force-pkgs-dirs

# Fail the build if the stack does not import, rather than at the first job.
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN pip install --no-cache-dir --upgrade-strategy only-if-needed "propka>=3.5.1" "prolif>=2.0.3" \
    && python -c "import openmm, pdbfixer, openmmforcefields, openff.toolkit, openff.nagl, mdtraj, fastapi, propka, prolif; print('OpenMM', openmm.__version__, 'PROPKA3 + ProLIF OK')"

EXPOSE 8000

# The image has no curl; Python is always there.
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD /opt/conda/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

# Run through micromamba's entrypoint, which activates the environment.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# =============================================================================
# cuPotential's conda channel, from its GitHub release
# =============================================================================
# The plugin is pinned to OpenMM 8.4, Python 3.12 and CUDA 13.4, which
# environment.yml provides. Only its package checksum is checked: the tarball
# carries nothing else that is installed.
FROM mambaorg/micromamba:2.10.0 AS cupotential-channel
ARG CUPOTENTIAL_VERSION=0.3.5
ARG CUPOTENTIAL_SHA256=c7bf3065af1973fbdc9c6b1ef88fc0ac251c69c50e6d874bd137db519e496542
ADD --chown=$MAMBA_USER:$MAMBA_USER \
    https://github.com/NVIDIA/cuPotential/releases/download/v${CUPOTENTIAL_VERSION}/nv-openmm-plugin-conda-channel-${CUPOTENTIAL_VERSION}.tar.gz \
    /tmp/channel.tar.gz
RUN mkdir /tmp/channel \
    && tar -xzf /tmp/channel.tar.gz -C /tmp/channel --strip-components=1 \
    && rm /tmp/channel.tar.gz \
    && echo "${CUPOTENTIAL_SHA256}  /tmp/channel/linux-64/nv-openmm-plugin-${CUPOTENTIAL_VERSION}-py312_0.conda" | sha256sum -c -

# =============================================================================
# CPU-only stage
# =============================================================================
FROM md-env AS cpu-final

WORKDIR /app
COPY --chown=$MAMBA_USER:$MAMBA_USER bench/ ./bench/
COPY --chown=$MAMBA_USER:$MAMBA_USER md_defaults.yaml ./
COPY --chown=$MAMBA_USER:$MAMBA_USER app/ ./app/

# =============================================================================
# GPU architecture stages. cuPotential 0.3.5 publishes a linux-64 package;
# ARM retains the CUDA-enabled stock OpenMM environment.
# =============================================================================
FROM md-env AS gpu-arm64
FROM gpu-arm64 AS gpu-aarch64
FROM md-env AS gpu-amd64

# Bind-mounted rather than copied, so the 0.6 GB package is not left in a layer.
ARG CUPOTENTIAL_VERSION=0.3.5
RUN --mount=type=bind,from=cupotential-channel,source=/tmp/channel,target=/tmp/cupotential-channel \
    micromamba install -y -n base --freeze-installed -c /tmp/cupotential-channel -c conda-forge \
        nv-openmm-plugin=${CUPOTENTIAL_VERSION} \
    && micromamba clean --all --yes --force-pkgs-dirs
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN python -c "import nv_openmm_plugin, openmm; print('OpenMM', openmm.__version__, 'with nv_openmm_plugin')"

FROM gpu-amd64 AS gpu-x86_64
FROM gpu-${TARGETARCH} AS gpu-final

# conda's ocl-icd-system reads vendor files from /etc/OpenCL/vendors; the NVIDIA
# runtime mounts the library but not the vendor file.
USER root
RUN mkdir -p /etc/OpenCL/vendors \
    && echo "libnvidia-opencl.so.1" > /etc/OpenCL/vendors/nvidia.icd
# The environment's CUDA 13.4 needs driver R615. On an older driver (R535 to
# R610 branches, data center and professional RTX GPUs) the NVIDIA Container
# Toolkit loads libcuda from here instead of the host's, and ignores it once
# the host driver is new enough. Without it, OpenMM's runtime-compiled kernels
# fail with CUDA_ERROR_UNSUPPORTED_PTX_VERSION.
COPY --from=cuda-compat /usr/local/cuda-13.4/compat/ /usr/local/cuda/compat/
USER $MAMBA_USER

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app
COPY --chown=$MAMBA_USER:$MAMBA_USER bench/ ./bench/
COPY --chown=$MAMBA_USER:$MAMBA_USER md_defaults.yaml ./
COPY --chown=$MAMBA_USER:$MAMBA_USER app/ ./app/
