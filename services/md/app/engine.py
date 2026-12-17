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

"""cuPotential: NVIDIA's CUDA nonbonded force, integrator and barostat for OpenMM.

A job's System is built with OpenMM's own forces, and every check and summary
reads that one. Only the copy handed to a CUDA Simulation is converted, so the
OpenCL and CPU fallbacks, and anything that inspects the System, are unchanged.

The plugin (nv-openmm-plugin) is installed in the GPU image only. It runs CUDA
in single or mixed precision, PME or LJPME at an Ewald tolerance of 5e-4, and
needs each periodic box dimension to be at least three cutoffs; a box that is
too small fails at the first force evaluation, not at Context creation, so the
caller evaluates once before settling on cuPotential.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import openmm
from openmm import XmlSerializer

from .defaults import MDParameters

logger = logging.getLogger(__name__)

CUPOTENTIAL = "cupotential"
OPENMM = "openmm"
AUTO = "auto"
EWALD_ERROR_TOLERANCE = 5e-4
PACKAGE = "nv-openmm-plugin"


@lru_cache(maxsize=1)
def _load() -> tuple[Any, Optional[str], bool]:
    """(module or None, error or None, installed)."""
    try:
        import nv_openmm_plugin
    except ModuleNotFoundError as exc:
        return None, str(exc), False
    except Exception as exc:  # installed but broken: a missing library, a driver it cannot use
        logger.warning("cuPotential is installed but does not load: %s", exc)
        return None, f"{type(exc).__name__}: {exc}", True
    return nv_openmm_plugin, None, True


def _module():
    module, error, _ = _load()
    if module is None:
        raise RuntimeError(f"cuPotential is not available: {error}")
    return module


def version() -> Optional[str]:
    """The plugin's version: from pip's metadata, or conda's, since the conda package has no dist-info."""
    try:
        return importlib.metadata.version(PACKAGE)
    except importlib.metadata.PackageNotFoundError:
        pass
    for record in sorted((Path(sys.prefix) / "conda-meta").glob(f"{PACKAGE}-*.json")):
        try:
            return json.loads(record.read_text())["version"]
        except (OSError, ValueError, KeyError):
            continue
    return None


def available() -> dict[str, Any]:
    module, error, installed = _load()
    return {"available": module is not None, "installed": installed, "version": version(), "error": error}


def ineligible(params: MDParameters) -> Optional[str]:
    """Why this job's parameters cannot run on cuPotential, or None."""
    if not params.explicit:
        return "implicit solvent (cuPotential needs a periodic PME system)"
    if abs(params.system.ewald_error_tolerance - EWALD_ERROR_TOLERANCE) > 1e-12:
        return (f"system.ewald_error_tolerance {params.system.ewald_error_tolerance:g} "
                f"(cuPotential needs {EWALD_ERROR_TOLERANCE:g})")
    if params.platform.precision == "double":
        return "double precision (cuPotential runs single or mixed)"
    if "CUDA" not in params.platform.preference:
        return "CUDA is not in platform.preference"
    return None


def barostat_index(system: openmm.System) -> Optional[int]:
    """The MonteCarloBarostat, OpenMM's or cuPotential's (both are named so)."""
    for i, force in enumerate(system.getForces()):
        if type(force).__name__ == "MonteCarloBarostat":
            return i
    return None


def convert(system: openmm.System) -> openmm.System:
    """A copy of ``system`` with cuPotential's NonbondedForce and MonteCarloBarostat, and no CMMotionRemover.

    cuPotential's integrator removes the centre-of-mass motion itself, so a
    CMMotionRemover would do it a second time.
    """
    nv = _module()
    copy = XmlSerializer.deserialize(XmlSerializer.serialize(system))
    for i in reversed(range(copy.getNumForces())):
        force = copy.getForce(i)
        if isinstance(force, openmm.NonbondedForce):
            replacement = nv.NonbondedForce(force)
            replacement.setForceGroup(force.getForceGroup())
        elif isinstance(force, openmm.MonteCarloBarostat):
            replacement = nv.MonteCarloBarostat(force.getDefaultPressure(), force.getDefaultTemperature(),
                                                force.getFrequency(), force.getRandomNumberSeed())
        elif isinstance(force, openmm.CMMotionRemover):
            replacement = None
        else:
            continue
        copy.removeForce(i)
        if replacement is not None:
            copy.addForce(replacement)
    return copy


def integrator(temperature, friction, step_size):
    """cuPotential's LangevinMiddleIntegrator: stock's BAOAB, with centre-of-mass removal every 100 steps."""
    return _module().LangevinMiddleIntegrator(temperature, friction, step_size)
