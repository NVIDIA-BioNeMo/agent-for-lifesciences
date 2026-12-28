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

# Retrosynthetic route search service (CPU only).
#
# The image carries the search code and the ONNX runtime, but NOT the trained
# expansion policy or the stock files: those are ~1 GB, licensed separately by
# their publishers, and are mounted at /models. The service starts without them
# and reports itself not ready, which is what lets the tool in front of it
# degrade out of the catalog instead of failing calls.
#
# AiZynthFinder requires Python >=3.10,<3.13.

FROM python:3.12-slim-bookworm

# curl for the healthcheck; the rest are native runtime libs RDKit and the
# ONNX runtime link against.
RUN apt-get update \
 && DEBIAN_FRONTEND="noninteractive" \
    apt-get install -y --no-install-recommends \
      curl \
      libgomp1 \
      libxext6 \
      libxrender1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Fail the build, not the first request, if the search package is unimportable.
# The models are deliberately not checked here: they are a runtime mount.
# The package exposes no __version__ attribute, hence importlib.metadata. The
# AiZynthFinder import is the one that matters: it is what app/planner.py
# constructs, and it drags in dask, pyarrow and numpy, whose version pins
# resolve cleanly and then disagree at import time if the requirements drift.
RUN python3 -c "\
import importlib.metadata as md, rdkit; \
from aizynthfinder.aizynthfinder import AiZynthFinder; \
import numpy, pyarrow; \
assert numpy.__version__.startswith('1.'), f'expected numpy 1.x, got {numpy.__version__}'; \
print('aizynthfinder', md.version('aizynthfinder'), 'rdkit', rdkit.__version__, \
      'numpy', numpy.__version__, 'pyarrow', pyarrow.__version__)"

COPY app/ ./app/

# Where an operator mounts the output of `download_public_data`.
ENV AIZYNTH_CONFIG=/models/config.yml

EXPOSE 8000

# /ready, not /health: the process answers /health as soon as uvicorn is up,
# and reports ready only once a search would actually run. A deployment with no
# models mounted stays unhealthy here by design -- compose marks it unhealthy,
# the backend does not register the tool, and nothing else notices.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/ready || exit 1

# One worker: AiZynthFinder is not thread-safe and the policy network is large
# enough that a second copy is a real memory cost.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
