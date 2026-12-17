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

"""Choosing an OpenMM platform and engine: the GPU when there is one, the CPU with a warning.

A platform can be registered and still fail when a Context is created (no
device visible, a driver too old for the image's CUDA), so the choice is made
by actually building the Simulation, in preference order. The engine is
cuPotential on CUDA when the job allows it (see engine.py), and stock OpenMM
otherwise or when cuPotential's Context fails.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import openmm
from openmm.app import Simulation

from . import engine as engines

logger = logging.getLogger(__name__)

GPU_PLATFORMS = ("CUDA", "OpenCL")
# The conda-forge build also ships AMD (HIP) plugins; on an NVIDIA or CPU host
# they always fail to load, and that is not worth telling anyone about.
_IGNORED_PLUGIN_FAILURES = ("HIP", "hiprtc")


def available_platforms() -> list[str]:
    return [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]


def plugin_load_failures() -> list[str]:
    return [
        failure
        for failure in openmm.Platform.getPluginLoadFailures()
        if not any(token in failure for token in _IGNORED_PLUGIN_FAILURES)
    ]


def platform_properties(name: str, precision: str) -> dict[str, str]:
    properties: dict[str, str] = {}
    if name in GPU_PLATFORMS:
        properties["Precision"] = precision
        device = os.environ.get("MD_CUDA_DEVICE_INDEX", "").strip()
        if device:
            properties["DeviceIndex"] = device
    return properties


def device_name(context: openmm.Context) -> str:
    platform = context.getPlatform()
    names = platform.getPropertyNames()
    for key in ("DeviceName", "OpenCLDeviceName"):
        if key in names:
            return platform.getPropertyValue(context, key)
    if platform.getName() == "CPU":
        return f"CPU ({platform.getPropertyValue(context, 'Threads')} threads)"
    return platform.getName()


@dataclass
class PlatformChoice:
    simulation: Simulation
    platform: str
    device: str
    warnings: list[dict[str, str]] = field(default_factory=list)
    engine: str = engines.OPENMM


def _try_cupotential(make, precision: str, engine: str, ineligible: Optional[str]
                     ) -> tuple[Optional[PlatformChoice], list[dict[str, str]]]:
    """A cuPotential Simulation on CUDA, or (None, warnings) to go on with stock OpenMM.

    Falling back is reported only when cuPotential was expected to run: not for
    a job whose parameters rule it out, an image without the plugin, or a
    container without CUDA (the platform fallback says so already).
    """
    state = engines.available()
    if ineligible is not None:
        reason, expected = ineligible, False
    elif not state["available"]:
        reason, expected = f"not available ({state['error']})", state["installed"]
    elif "CUDA" not in available_platforms():
        reason, expected = "the CUDA platform is not available in this container", False
    else:
        try:
            simulation = make(openmm.Platform.getPlatformByName("CUDA"), platform_properties("CUDA", precision),
                              engines.CUPOTENTIAL)
            # cuPotential sizes its cell list at the first evaluation, so a box it cannot take fails here.
            simulation.context.getState(getEnergy=True)
            return PlatformChoice(simulation, "CUDA", device_name(simulation.context), [], engines.CUPOTENTIAL), []
        except Exception as exc:  # e.g. a box under three cutoffs, which cuPotential's cell list rejects
            logger.warning("cuPotential failed: %s", exc)
            reason, expected = str(exc).strip(), True
    if engine == engines.CUPOTENTIAL:
        raise RuntimeError(f"platform.engine is cupotential, but cuPotential cannot run this job: {reason}")
    if not expected:
        return None, []
    return None, [{"code": "cupotential_fallback",
                   "message": f"Running on stock OpenMM, not cuPotential (about 3x slower): {reason}"}]


def build_simulation(
    make: Callable[[openmm.Platform, dict[str, str], str], Simulation],
    preference: list[str],
    precision: str,
    engine: str = engines.OPENMM,
    ineligible: Optional[str] = None,
) -> PlatformChoice:
    """``make(platform, properties, engine)`` with the first engine and platform that work.

    ``engine`` is platform.engine: auto tries cuPotential on CUDA first, unless
    ``ineligible`` says why the job cannot use it; cupotential fails rather than
    falling back to stock OpenMM.
    """
    early: list[dict[str, str]] = []
    if engine != engines.OPENMM:
        choice, early = _try_cupotential(make, precision, engine, ineligible)
        if choice is not None:
            return choice
    available = set(available_platforms())
    reasons: list[str] = []
    for name in preference:
        if name not in available:
            reasons.append(f"{name}: not available in this container")
            continue
        try:
            simulation = make(openmm.Platform.getPlatformByName(name), platform_properties(name, precision),
                              engines.OPENMM)
        except Exception as exc:  # OpenMMException for a missing device or driver
            reasons.append(f"{name}: {exc}")
            logger.warning("Platform %s failed: %s", name, exc)
            continue
        warnings = list(early)
        if name != preference[0]:
            code = "cpu_fallback" if name in ("CPU", "Reference") else "platform_fallback"
            message = (
                f"Running on {name}, not {preference[0]}. "
                + ("CPU runs are 40-100x slower than a GPU. " if code == "cpu_fallback" else "")
                + "Reasons: "
                + "; ".join(reasons)
            )
            warnings.append({"code": code, "message": message})
        return PlatformChoice(simulation, name, device_name(simulation.context), warnings)
    raise RuntimeError("No OpenMM platform could run this system: " + "; ".join(reasons))


def describe_gpu() -> dict[str, str]:
    """Name of the GPU a job would use, by building a one-particle Context."""
    for name in GPU_PLATFORMS:
        if name not in available_platforms():
            continue
        system = openmm.System()
        system.addParticle(1.0)
        integrator = openmm.VerletIntegrator(0.001)
        try:
            context = openmm.Context(
                system, integrator, openmm.Platform.getPlatformByName(name), platform_properties(name, "mixed")
            )
        except Exception as exc:
            logger.info("Platform %s unusable: %s", name, exc)
            continue
        described = {"platform": name, "device": device_name(context)}
        del context
        return described
    return {}
