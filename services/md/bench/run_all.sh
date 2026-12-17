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

# Run the Stage 0 benchmarks for one platform inside the MD image.
# Usage: bench/run_all.sh CUDA|CPU     (results go to $MD_BENCH_OUT, default /out)
set -euo pipefail

PLATFORM="${1:?usage: run_all.sh CUDA|CPU}"
OUT="${MD_BENCH_OUT:-/out}"
BENCH_DIR="$(cd "$(dirname "$0")" && pwd)"
OPENMM_BENCHMARK=/opt/conda/share/openmm/examples/benchmarks/benchmark.py
mkdir -p "$OUT"
cd "$BENCH_DIR"

python -m openmm.testInstallation | tee "$OUT/testInstallation_${PLATFORM}.txt"

# OpenMM's own suite: DHFR implicit (gbsa), DHFR explicit PME (pme), ApoA1 PME.
# hbonds = HBonds constraints with 1.5 amu hydrogens and a 4 fs step.
SECONDS_PER_TEST=30
[ "$PLATFORM" = CPU ] && SECONDS_PER_TEST=60
for ensemble in NVT NPT; do
  # benchmark.py opens its input PDBs relative to the working directory.
  (cd "$(dirname "$OPENMM_BENCHMARK")" && python "$OPENMM_BENCHMARK" --platform="$PLATFORM" \
    --test=gbsa,pme,apoa1pme --ensemble="$ensemble" --precision=mixed --bond-constraints=hbonds \
    --seconds="$SECONDS_PER_TEST" --style=table \
    --outfile="$OUT/openmm_benchmark_${PLATFORM}_${ensemble}.json")
done

python ubiquitin_implicit.py --platform="$PLATFORM"

if [ "$PLATFORM" = CPU ]; then
  python protein_ligand.py --platform=CPU --steps=1000
else
  python protein_ligand.py --platform="$PLATFORM"
  # Reporter cost only matters where the GPU outruns the host; 1 ns per case.
  python reporter_cost.py --platform="$PLATFORM" --ns=1.0
  python charges.py
fi
