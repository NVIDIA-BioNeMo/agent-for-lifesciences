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

# ADMET prediction + Project SAR modeling service (multi-stage CPU + GPU).
#
# Targets:
#   - gpu-final: CUDA PyTorch + GPU XGBoost (`device="cuda", tree_method="hist"`)
#                + Chemprop v2 MPNN with automatic runtime CPU fallback.
#   - cpu-final: Default stage (last). CPU-only PyTorch (`+cpu` guard, zero
#                nvidia-* wheels) + `xgboost-cpu` + Chemprop v2 CPU.

FROM python:3.12-slim-bookworm AS admet-base

# Transitive native runtime libs needed by RDKit Draw and cuik_molmaker/XGBoost.
RUN apt-get update \
 && DEBIAN_FRONTEND="noninteractive" \
    apt-get install -y --no-install-recommends \
      curl \
      libexpat1 \
      libgomp1 \
      libxext6 \
      libxrender1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

# ---------------------------------------------------------------------------
# GPU target: CUDA PyTorch + GPU XGBoost + Chemprop v2 MPNN (auto CPU fallback)
# ---------------------------------------------------------------------------
FROM admet-base AS gpu-final

RUN pip install --no-cache-dir \
      -r requirements.txt \
      "xgboost>=2.1.0" \
      "scikit-learn>=1.4.0"

RUN python3 -c "\
import torch, xgboost, sklearn; \
from admet_ai.constants import DEFAULT_MODELS_DIR, DEFAULT_DRUGBANK_PATH; \
import pathlib; \
models = pathlib.Path(str(DEFAULT_MODELS_DIR)); \
assert models.is_dir(), f'ADMET-AI models directory missing: {models}'; \
assert sorted(p for p in models.iterdir() if p.is_dir()), f'No model ensembles in {models}'; \
assert pathlib.Path(str(DEFAULT_DRUGBANK_PATH)).is_file(), 'DrugBank reference set missing'; \
print('ADMET gpu-final OK: torch', torch.__version__, 'xgboost', xgboost.__version__)"

ENV ADMET_DEVICE_MODE=auto
COPY app/ ./app/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------
# CPU target (default): +cpu PyTorch guard + xgboost-cpu + zero nvidia-* wheels
# ---------------------------------------------------------------------------
FROM admet-base AS cpu-final

RUN pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r requirements.txt \
      "xgboost-cpu>=2.1.0" \
      "scikit-learn>=1.4.0"

# PyPI's Linux torch wheels depend on ~2 GB of nvidia-* CUDA wheels; the +cpu
# build from the index above does not. Fail here if the resolver ever prefers
# the CUDA wheel on the cpu-final image.
RUN python3 -c "\
import importlib.metadata as md, torch, xgboost, sklearn; \
assert torch.__version__.endswith('+cpu'), f'expected a +cpu torch build, got {torch.__version__}'; \
cuda = sorted(d.metadata['Name'] for d in md.distributions() if d.metadata['Name'].lower().startswith('nvidia-')); \
assert not cuda, f'CUDA wheels installed: {cuda}'; \
print('torch', torch.__version__, 'xgboost', xgboost.__version__, '(CPU-only, no nvidia-* wheels)')"

RUN python3 -c "\
from admet_ai.constants import DEFAULT_MODELS_DIR, DEFAULT_DRUGBANK_PATH; \
import pathlib; \
models = pathlib.Path(str(DEFAULT_MODELS_DIR)); \
assert models.is_dir(), f'ADMET-AI models directory missing: {models}'; \
ensembles = sorted(p for p in models.iterdir() if p.is_dir()); \
assert ensembles, f'No model ensembles in {models}'; \
assert pathlib.Path(str(DEFAULT_DRUGBANK_PATH)).is_file(), 'DrugBank reference set missing'; \
print(f'ADMET-AI weights present: {len(ensembles)} ensembles')"

ENV ADMET_DEVICE_MODE=cpu
COPY app/ ./app/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
