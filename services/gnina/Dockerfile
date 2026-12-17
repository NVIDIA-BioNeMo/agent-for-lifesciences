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

# GNINA CNN Rescoring & Docking Microservice
#
# Isolated microservice wrapping the GNINA v1.3.2 CLI (GPL-2.0/Apache-2.0
# dual-licensed binary linked with OpenBabel) via subprocess, keeping GPL code
# strictly out of the Apache-2.0 backend process.
#
# Upstream GNINA v1.3.2 dynamically links libcudnn.so.9 even in --no_gpu mode,
# so both cpu-final and gpu-final share the CUDA 12.8 + cuDNN 9 userspace runtime
# base. cpu-final forces --no_gpu and runs on any CPU-only node (no NVIDIA driver
# required); gpu-final enables CUDA acceleration with automatic --no_gpu fallback.
#
# Build options:
#   CPU-only:    docker build --target cpu-final -t aevom-gnina .
#   GPU-enabled: docker build --target gpu-final -t aevom-gnina-gpu .

ARG TARGETARCH
ARG GNINA_VERSION=1.3.2
ARG GNINA_SHA256=714ef2928a22c7b20680ccfeade3c2a652a4e452a1f64343da541434528ed9cd

# ARM requires the CUDA compiler; keep the smaller runtime base for x86-64.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 AS base-amd64
FROM base-amd64 AS base-x86_64
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 AS base-arm64
FROM base-arm64 AS base-aarch64
FROM base-${TARGETARCH} AS gnina-base

ARG TARGETARCH
ARG GNINA_VERSION=1.3.2
ARG GNINA_SHA256=714ef2928a22c7b20680ccfeade3c2a652a4e452a1f64343da541434528ed9cd

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl python3 python3-pip libgomp1 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

# The release executable is x86-64 only. On ARM build the same GNINA version
# from source, using an ARM CUDA PyTorch wheel instead of upstream's x86 libtorch.
RUN set -eux; \
    arch="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    case "$arch" in \
      amd64|x86_64) \
        curl -fsSL --retry 3 --retry-delay 5 \
          "https://github.com/gnina/gnina/releases/download/v${GNINA_VERSION}/gnina.${GNINA_VERSION}.cuda12.8" \
          -o /usr/local/bin/gnina; \
        echo "${GNINA_SHA256}  /usr/local/bin/gnina" | sha256sum -c -; \
        chmod 0755 /usr/local/bin/gnina ;; \
      arm64|aarch64) \
        apt-get update; \
        apt-get install -y --no-install-recommends \
          build-essential cmake git libboost-all-dev libeigen3-dev \
          libgoogle-glog-dev libprotobuf-dev protobuf-compiler libhdf5-dev \
          libatlas-base-dev python3-dev librdkit-dev python3-numpy \
          libjsoncpp-dev libopenbabel-dev; \
        rm -rf /var/lib/apt/lists/* ;; \
      *) echo "Unsupported GNINA architecture: $arch" >&2; exit 1 ;; esac
RUN set -e; case "${TARGETARCH:-$(dpkg --print-architecture)}" in arm64|aarch64) \
        pip3 install --no-cache-dir --break-system-packages \
          torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 ;; esac
RUN set -e; case "${TARGETARCH:-$(dpkg --print-architecture)}" in arm64|aarch64) \
        git clone --depth 1 --branch "v${GNINA_VERSION}" https://github.com/gnina/gnina.git /tmp/gnina ;; esac
RUN set -eux; case "${TARGETARCH:-$(dpkg --print-architecture)}" in arm64|aarch64) \
        pip3 install --no-cache-dir --break-system-packages pytest; \
        # Boost.Python emits this warning with Ubuntu 24.04 GCC; libmolgrid uses -Werror. \
        export CXXFLAGS="-Wno-error=maybe-uninitialized"; \
        torch_prefix="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"; \
        TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0;10.0;12.0" \
          cmake -S /tmp/gnina -B /tmp/gnina/build \
          -DCMAKE_PREFIX_PATH="$torch_prefix" -DUSE_SYSTEM_NVTX=ON \
          -DCMAKE_CUDA_FLAGS=-DEIGEN_DONT_VECTORIZE; \
        cmake --build /tmp/gnina/build --parallel 4; \
        cmake --install /tmp/gnina/build; \
        ldconfig; \
        rm -rf /tmp/gnina ;; \
    esac

# Register the ARM wheel's shared libraries for the installed executable.
RUN case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
      arm64|aarch64) python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))' > /etc/ld.so.conf.d/gnina-torch.conf; ldconfig ;; \
    esac

# Verify shared libraries and CLI at build time (libcuda.so.1 is mounted by the GPU runtime).
RUN missing="$(ldd /usr/local/bin/gnina | grep 'not found' | grep -v 'libcuda\.so\.1' || true)" && \
    if [ -n "$missing" ]; then echo "gnina has unresolved libraries: $missing" >&2; exit 1; fi && \
    /usr/local/bin/gnina --version

COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ ./app/

ENV GNINA_BINARY=/usr/local/bin/gnina

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# =============================================================================
# CPU-only stage: forces --no_gpu; runs on CPU-only nodes without an NVIDIA GPU
# =============================================================================
FROM gnina-base AS cpu-final

ENV GNINA_DEFAULT_DEVICE=cpu
ENV GNINA_FORCE_CPU=true
ENV GNINA_MAX_CONCURRENT_JOBS=2

# =============================================================================
# GPU stage: CUDA 12.8 + cuDNN 9 CNN acceleration with automatic --no_gpu fallback
# =============================================================================
FROM gnina-base AS gpu-final

ENV GNINA_DEFAULT_DEVICE=auto
ENV GNINA_FORCE_CPU=false
ENV GNINA_MAX_CONCURRENT_JOBS=1
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
