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

"""MD parameters: md_defaults.yaml, plus a request's partial overrides.

The YAML is the only place a default lives. These models give it a schema, so
a misspelt or out-of-range override is rejected at submission rather than
discovered halfway through a run.
"""

from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULTS_PATH = Path(
    os.environ.get("MD_DEFAULTS_PATH", Path(__file__).resolve().parent.parent / "md_defaults.yaml")
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _installed_small_molecule_forcefields() -> Optional[list[str]]:
    try:
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    except ImportError:  # outside the md image (backend parity tests)
        return None
    return list(SMIRNOFFTemplateGenerator.INSTALLED_FORCEFIELDS)


class ForceFieldSpec(_Strict):
    protein: str
    water: str
    implicit_protein: str
    small_molecule: str

    @field_validator("small_molecule")
    @classmethod
    def _installed(cls, value: str) -> str:
        installed = _installed_small_molecule_forcefields()
        if installed is not None and value not in installed:
            raise ValueError(f"small_molecule force field {value!r} is not installed; one of {installed}")
        return value


class LigandParameters(_Strict):
    charge_method: Literal["nagl", "am1bcc"]
    nagl_model: str
    protonation: Literal["as_given"]
    warn_net_charge_above: int = Field(ge=0)


class Prep(_Strict):
    ph: float = Field(ge=0.0, le=14.0)
    protonation_method: Literal["pdbfixer", "propka"] = "pdbfixer"
    flip_sidechains: bool = False
    add_missing_atoms: bool
    add_missing_residues: bool
    cap_termini: bool = False
    keep_crystal_waters: bool
    keep_pocket_waters_within_nm: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    keep_metals: bool = False
    forcefield: ForceFieldSpec
    ligand: LigandParameters


class ExplicitSolvent(_Strict):
    sizing: Literal["padding", "box_size", "num_waters"]
    padding_nm: float = Field(gt=0.0, le=5.0)
    box_size_nm: Optional[float] = Field(default=None, gt=0.0, le=50.0)
    num_waters: Optional[int] = Field(default=None, gt=0)
    box_shape: Literal["cube", "dodecahedron", "octahedron"]
    ionic_strength_molar: float = Field(ge=0.0, le=5.0)
    positive_ion: Literal["Na+", "K+", "Li+", "Rb+", "Cs+"]
    negative_ion: Literal["Cl-", "F-", "Br-", "I-"]
    neutralize: bool

    @model_validator(mode="after")
    def _sizing_matches_its_value(self) -> "ExplicitSolvent":
        for mode, key in (("box_size", "box_size_nm"), ("num_waters", "num_waters")):
            value = getattr(self, key)
            if self.sizing == mode and value is None:
                raise ValueError(f"solvent.explicit.sizing '{mode}' needs solvent.explicit.{key}")
            if self.sizing != mode and value is not None:
                raise ValueError(
                    f"solvent.explicit.{key} applies only to sizing '{mode}', not '{self.sizing}'"
                )
        return self


class ImplicitSolvent(_Strict):
    model: Literal["GBn2", "OBC2"]
    solute_dielectric: float = Field(gt=0.0)
    solvent_dielectric: float = Field(gt=0.0)
    implicit_salt_molar: float = Field(ge=0.0, le=5.0)
    nonbonded_method: Literal["NoCutoff", "CutoffNonPeriodic"]
    nonbonded_cutoff_nm: float = Field(gt=0.0)


class Solvent(_Strict):
    model: Literal["explicit", "implicit"]
    explicit: ExplicitSolvent
    implicit: ImplicitSolvent


class SystemSpec(_Strict):
    nonbonded_method: Literal["PME", "LJPME"]
    nonbonded_cutoff_nm: float = Field(ge=0.5, le=2.0)
    ewald_error_tolerance: float = Field(gt=0.0, le=0.01)
    use_dispersion_correction: bool
    constraints: Literal["HBonds", "AllBonds", "HAngles"]
    rigid_water: bool
    hydrogen_mass_amu: float = Field(ge=1.0, le=4.0)


class Integrator(_Strict):
    type: Literal["LangevinMiddleIntegrator"]
    temperature_k: float = Field(gt=0.0, le=1000.0)
    friction_per_ps: float = Field(gt=0.0)


class Barostat(_Strict):
    type: Literal["MonteCarloBarostat"]
    pressure_bar: float = Field(gt=0.0, le=10000.0)
    frequency_steps: int = Field(ge=1)


ENGINES = ("auto", "cupotential", "openmm")
ENGINE_ENV = "MD_ENGINE"


class PlatformSpec(_Strict):
    preference: list[Literal["CUDA", "OpenCL", "CPU", "Reference"]] = Field(min_length=1)
    precision: Literal["single", "mixed", "double"]
    cpu_long_run_threshold_hours: float = Field(gt=0.0)
    engine: Literal["auto", "cupotential", "openmm"]


class Minimize(_Strict):
    tolerance_kj_mol_nm: float = Field(gt=0.0)
    max_iterations: int = Field(ge=0)


class Stage(_Strict):
    name: str
    ensemble: Literal["NVT", "NPT"]
    duration_ps: float = Field(ge=0.0)
    timestep_fs: float = Field(gt=0.0, le=5.0)
    start_temperature_k: Optional[float] = Field(default=None, gt=0.0, le=1000.0)
    restraint: Literal["none", "heavy_solute", "backbone"] = "none"
    restraint_k_kj_mol_nm2: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _restraint_has_a_strength(self) -> "Stage":
        if self.restraint != "none" and self.restraint_k_kj_mol_nm2 <= 0:
            raise ValueError(f"stage '{self.name}': restraint '{self.restraint}' needs restraint_k_kj_mol_nm2 > 0")
        return self


class Protocol(_Strict):
    stages: list[Stage] = Field(min_length=1)


class ConvergenceChecks(_Strict):
    density_g_ml: tuple[float, float]
    temperature_tolerance_k: float = Field(gt=0.0)
    max_volume_drift_percent: float = Field(gt=0.0)
    max_ligand_rmsd_nm: float = Field(gt=0.0)

    @field_validator("density_g_ml")
    @classmethod
    def _ordered(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0 < value[0] < value[1]:
            raise ValueError("density_g_ml must be [low, high] with 0 < low < high")
        return value


class Equilibration(_Strict):
    minimize: Minimize
    explicit: Protocol
    implicit: Protocol
    convergence_checks: ConvergenceChecks

    @field_validator("implicit")
    @classmethod
    def _implicit_has_no_barostat(cls, value: Protocol) -> Protocol:
        npt = [stage.name for stage in value.stages if stage.ensemble == "NPT"]
        if npt:
            raise ValueError(
                f"implicit solvent has no barostat, so its stages must be NVT; NPT stage(s): {', '.join(npt)}"
            )
        return value


class Output(_Strict):
    trajectory_format: Literal["dcd"]
    trajectory_atoms: Literal["solute", "all"]
    trajectory_interval_ps: float = Field(gt=0.0)
    state_data_interval_ps: float = Field(gt=0.0)
    peek_frame_interval_ps: float = Field(gt=0.0)


def _whole(value: float) -> bool:
    return abs(value - round(value)) < 1e-6 and round(value) > 0


class Hydration(_Strict):
    """Hydration-site analysis over an MDsm, run in the service as each chunk finishes.

    Off by default. It records sites down to ``occupancy_floor`` and applies no
    other threshold, so the cutoffs a caller cares about can be chosen after the
    run instead of before it.
    """

    enabled: bool = False
    center_nm: Optional[list[float]] = None   # the site centre, in this system's frame
    radius_nm: float = Field(default=0.8, gt=0.0, le=2.0)
    cluster_radius_nm: float = Field(default=0.1, gt=0.0, le=0.3)
    occupancy_floor: float = Field(default=0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _enabled_has_a_centre(self) -> "Hydration":
        if self.enabled and (self.center_nm is None or len(self.center_nm) != 3):
            raise ValueError("production.hydration: enabled needs center_nm as [x, y, z] in nm")
        return self


class Production(_Strict):
    duration_ns: float = Field(gt=0.0, le=100000.0)
    ensemble: Literal["NPT", "NVT"]
    timestep_fs: float = Field(gt=0.0, le=5.0)
    trajectory_format: Literal["xtc"]
    trajectory_atoms: Literal["all", "solute", "solute_and_ions"]
    trajectory_interval_ps: float = Field(gt=0.0)
    chunk_ns: float = Field(gt=0.0)
    state_data_interval_ps: float = Field(gt=0.0)
    checkpoint_interval_ns: float = Field(gt=0.0)
    peek_frame_interval_ps: float = Field(gt=0.0)
    ligand_left_pocket_nm: float = Field(gt=0.0)
    # Held heavy atoms are what a hydration-site analysis needs: the water has to
    # sample a pocket that stays put, or the sites are an average over shapes.
    restraint: Literal["none", "heavy_solute", "backbone"] = "none"
    restraint_k_kj_mol_nm2: float = Field(default=0.0, ge=0.0)
    hydration: Hydration = Field(default_factory=Hydration)

    @model_validator(mode="after")
    def _restraint_has_a_strength(self) -> "Production":
        if self.restraint != "none" and self.restraint_k_kj_mol_nm2 <= 0:
            raise ValueError(f"production: restraint '{self.restraint}' needs restraint_k_kj_mol_nm2 > 0")
        return self

    @model_validator(mode="after")
    def _intervals_nest(self) -> "Production":
        step_ps = self.timestep_fs / 1000.0
        checks = [
            (self.chunk_ns / self.checkpoint_interval_ns, "chunk_ns must be a whole multiple of checkpoint_interval_ns"),
            (self.chunk_ns * 1000.0 / self.trajectory_interval_ps,
             "chunk_ns must hold a whole number of trajectory_interval_ps"),
            (self.trajectory_interval_ps / step_ps, "trajectory_interval_ps must be a whole number of timesteps"),
            (self.checkpoint_interval_ns * 1000.0 / self.state_data_interval_ps,
             "checkpoint_interval_ns must hold a whole number of state_data_interval_ps"),
        ]
        for ratio, message in checks:
            if not _whole(ratio):
                raise ValueError(f"production: {message}")
        return self


class Viewing(_Strict):
    atoms: Literal["solute", "all"]
    superpose: Literal["backbone", "ca", "none"]
    max_frames: int = Field(ge=10)
    max_decoded_mb: float = Field(gt=0.0)


class MDParameters(_Strict):
    prep: Prep
    solvent: Solvent
    system: SystemSpec
    integrator: Integrator
    barostat: Barostat
    platform: PlatformSpec
    equilibration: Equilibration
    output: Output
    production: Production
    viewing: Viewing

    @property
    def explicit(self) -> bool:
        return self.solvent.model == "explicit"

    def active_stages(self) -> list[Stage]:
        """The protocol for this job's solvent model."""
        return (self.equilibration.explicit if self.explicit else self.equilibration.implicit).stages

    @model_validator(mode="after")
    def _recorded_stage_runs(self) -> "MDParameters":
        if self.active_stages()[-1].duration_ps <= 0:
            raise ValueError("the last equilibration stage is the one recorded and must be longer than 0 ps")
        return self


@lru_cache(maxsize=1)
def load_defaults() -> dict[str, Any]:
    """The defaults as written in md_defaults.yaml, with MD_ENGINE, when set, as platform.engine."""
    with open(DEFAULTS_PATH) as handle:
        raw = yaml.safe_load(handle)
    engine = os.environ.get(ENGINE_ENV, "").strip()
    if engine:
        if engine not in ENGINES:
            raise ValueError(f"{ENGINE_ENV}={engine!r}: use one of {', '.join(ENGINES)}")
        raw["platform"]["engine"] = engine
    MDParameters.model_validate(raw)  # the file itself must satisfy the schema
    return raw


def _merge(base: dict[str, Any], override: dict[str, Any], path: str = "") -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        where = f"{path}.{key}" if path else key
        if key not in merged:
            raise ValueError(f"unknown parameter '{where}' (see GET /defaults)")
        if isinstance(merged[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"parameter '{where}' is a section; give it an object")
            merged[key] = _merge(merged[key], value, where)
        else:
            merged[key] = value
    return merged


def resolve(overrides: Optional[dict[str, Any]] = None, duration_ps: Optional[float] = None) -> MDParameters:
    """Defaults with ``overrides`` applied; ``duration_ps`` sets the recorded (last) stage.

    The recorded stage is the last one of the protocol for the job's solvent model.
    """
    merged = _merge(load_defaults(), overrides or {})
    if duration_ps is not None:
        model = (merged.get("solvent") or {}).get("model")
        protocol = (merged.get("equilibration") or {}).get(model) or {}
        stages = protocol.get("stages") if isinstance(protocol, dict) else None
        if isinstance(stages, list) and stages and isinstance(stages[-1], dict):
            stages[-1]["duration_ps"] = duration_ps
    return MDParameters.model_validate(merged)


def resolve_production(
    overrides: Optional[dict[str, Any]] = None,
    duration_ns: Optional[float] = None,
    trajectory_interval_ps: Optional[float] = None,
) -> MDParameters:
    """Parameters for an MDsm: defaults, then overrides, then the top-level shortcuts."""
    merged = _merge(load_defaults(), overrides or {})
    production = merged.get("production")
    if isinstance(production, dict):
        if duration_ns is not None:
            production["duration_ns"] = duration_ns
        if trajectory_interval_ps is not None:
            production["trajectory_interval_ps"] = trajectory_interval_ps
    params = MDParameters.model_validate(merged)
    if params.production.ensemble == "NPT" and not params.explicit:
        raise ValueError("production.ensemble NPT needs explicit solvent; implicit solvent has no barostat (use NVT)")
    return params
