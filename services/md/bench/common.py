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

"""Shared helpers for the Stage 0 benchmark scripts."""

import json
import os
import time
from pathlib import Path

import openmm
from openmm import unit

OUT = Path(os.environ.get("MD_BENCH_OUT", "/out"))


def platform_and_properties(name: str) -> tuple[openmm.Platform, dict[str, str]]:
    platform = openmm.Platform.getPlatformByName(name)
    properties = {"Precision": "mixed"} if name in ("CUDA", "OpenCL") else {}
    return platform, properties


def device_name(context: openmm.Context) -> str:
    platform = context.getPlatform()
    for key in ("DeviceName", "CudaDeviceName", "OpenCLDeviceName"):
        if key in platform.getPropertyNames():
            return platform.getPropertyValue(context, key)
    if platform.getName() == "CPU":
        return f"CPU ({platform.getPropertyValue(context, 'Threads')} threads)"
    return platform.getName()


def ns_per_day(steps: int, timestep: unit.Quantity, seconds: float) -> float:
    simulated_ns = steps * timestep.value_in_unit(unit.nanosecond)
    return simulated_ns / seconds * 86400.0


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start


def write_result(name: str, result: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
