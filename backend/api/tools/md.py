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

"""Molecular dynamics tools, backed by the md service (OpenMM).

- ``md_equilibrate`` submits an MDeq job and returns at once (BackgroundTool);
  the reconciler stores its topology, trajectory and log when it finishes.
- ``md_get_defaults`` shows every MD parameter and its default.
- ``job_status`` reports on any background job of the caller's session.

Defaults live only in services/md/md_defaults.yaml. The tool sends just what
the model set and the service resolves the rest; ``DOCUMENTED_DEFAULTS`` are
the values the schema quotes to the model, and a test holds them to the YAML.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from api.jobs.store import JobStore, SqlJobStore
from api.storage import (
    ArtifactNotFoundError,
    InvalidReferenceError,
    MultiRecordError,
    retrieve_molecule,
    retrieve_molecule_with_metadata,
)
from api.storage.envelope import ArtifactProvenance
from api.storage.service import MD_ARTIFACT_MAX_BYTES

from .base import (
    BackgroundSubmitError,
    BackgroundTool,
    BaseTool,
    ContainerTool,
    DataIOCategory,
    JobPoll,
    SubmittedJob,
    ToolResult,
    ToolType,
)

logger = logging.getLogger(__name__)

SERVICE_URL_ENV = "MD_SERVICE_URL"

# What the schema tells the model the defaults are, keyed by their path in
# md_defaults.yaml. backend/api/tests/test_md_tools.py checks these against
# the file, so the descriptions cannot drift from what the service does.
DOCUMENTED_DEFAULTS: dict[tuple, Any] = {
    ("solvent", "model"): "explicit",
    ("solvent", "explicit", "box_shape"): "dodecahedron",
    ("solvent", "explicit", "padding_nm"): 1.0,
    ("solvent", "explicit", "ionic_strength_molar"): 0.15,
    ("prep", "forcefield", "protein"): "amberfb15.xml",
    ("prep", "forcefield", "water"): "tip3pfb.xml",
    ("equilibration", "explicit", "stages", 0, "duration_ps"): 100.0,
    ("equilibration", "explicit", "stages", 0, "timestep_fs"): 2.0,
    ("equilibration", "explicit", "stages", 0, "start_temperature_k"): 50.0,
    ("equilibration", "explicit", "stages", 1, "duration_ps"): 500.0,
    ("equilibration", "explicit", "stages", 1, "timestep_fs"): 2.0,
    ("equilibration", "explicit", "stages", -1, "duration_ps"): 500.0,
    ("equilibration", "explicit", "stages", -1, "timestep_fs"): 4.0,
    ("equilibration", "implicit", "stages", 0, "duration_ps"): 10.0,
    ("equilibration", "implicit", "stages", -1, "duration_ps"): 100.0,
    ("integrator", "temperature_k"): 300.0,
    ("solvent", "implicit", "model"): "GBn2",
    ("solvent", "implicit", "implicit_salt_molar"): 0.15,
    ("prep", "ph"): 7.4,
    ("output", "trajectory_interval_ps"): 1.0,
    ("production", "duration_ns"): 100.0,
    ("production", "timestep_fs"): 4.0,
    ("production", "trajectory_interval_ps"): 10.0,
    ("production", "trajectory_atoms"): "all",
    ("production", "chunk_ns"): 10.0,
    ("platform", "cpu_long_run_threshold_hours"): 2.0,
    ("viewing", "max_frames"): 5000,
    ("prep", "forcefield", "small_molecule"): "openff-2.3.0",
    ("prep", "ligand", "charge_method"): "nagl",
    ("equilibration", "convergence_checks", "max_ligand_rmsd_nm"): 0.3,
    ("production", "ligand_left_pocket_nm"): 0.5,
}

MAX_TRAJECTORY_MB = 20
SOLVENT_MODELS = ("explicit", "implicit")

# What an MDeq job produces, by output name, and the artifact type of each.
OUTPUT_TYPES = {"topology": "pdb", "trajectory": "dcd", "state": "csv", "system": "pdb", "checkpoint": "openmm_state"}
# Presigned upload URLs only need to outlive one upload of the outputs.
UPLOAD_URL_TTL_S = 3600
# Largest trajectory when outputs go to the blob store: under the 5 GB a single
# presigned PUT may carry, and under the session quota.
BLOB_TRAJECTORY_MAX_BYTES = 4 * 1024**3


def _d(*path: Any) -> Any:
    return DOCUMENTED_DEFAULTS[path]


def md_service_url() -> Optional[str]:
    """The md service, or None when this deployment has none.

    Only the first URL is used even if several are listed: a job lives on the
    instance that accepted it, so its status and outputs must be asked there.
    """
    raw = os.environ.get(SERVICE_URL_ENV, "")
    urls = [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    return urls[0] if urls else None


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    detail = body.get("detail", body) if isinstance(body, dict) else body
    return str(detail)[:1000]


class _MDServiceClient:
    """The few calls the tools make; ``transport`` lets tests stand in for the service."""

    transport: Optional[httpx.AsyncBaseTransport] = None

    @property
    def service_url(self) -> str:
        return md_service_url() or "http://md:8000"

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.service_url, timeout=timeout, transport=self.transport)


class MDEquilibrateTool(_MDServiceClient, BackgroundTool):
    @property
    def name(self) -> str:
        return "md_equilibrate"

    @property
    def job_type(self) -> str:
        return "MDeq"

    @property
    def summary_template(self) -> str:
        return "Starting an MD equilibration of {structure_ref}..."

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Equilibrate a protein with molecular dynamics (OpenMM) as a background job, and record "
                    "a trajectory of the protein. Returns a job id at once; the job runs while the "
                    "conversation continues, its progress shows in the Task strip, and when it finishes "
                    "its outputs are stored in this session. "
                    "Default: explicit solvent (AMBER-FB15 protein, TIP3P-FB water, a "
                    f"{_d('solvent', 'explicit', 'box_shape')} box with "
                    f"{_d('solvent', 'explicit', 'padding_nm'):g} nm padding, "
                    f"{_d('solvent', 'explicit', 'ionic_strength_molar'):g} M NaCl, neutralized; PME). "
                    "Protocol: minimize, heat from "
                    f"{_d('equilibration', 'explicit', 'stages', 0, 'start_temperature_k'):g} K over "
                    f"{_d('equilibration', 'explicit', 'stages', 0, 'duration_ps'):g} ps with the protein's "
                    "heavy atoms restrained, "
                    f"{_d('equilibration', 'explicit', 'stages', 1, 'duration_ps'):g} ps of restrained NPT, "
                    f"then {_d('equilibration', 'explicit', 'stages', -1, 'duration_ps'):g} ps of free NPT at "
                    f"{_d('equilibration', 'explicit', 'stages', -1, 'timestep_fs'):g} fs, which is recorded "
                    f"(one frame per {_d('output', 'trajectory_interval_ps'):g} ps) and checked for "
                    "convergence (density, temperature, volume drift). "
                    f"{_d('integrator', 'temperature_k'):g} K, protonation at pH {_d('prep', 'ph'):g}. "
                    "About 2 minutes on a GPU for a small protein, 45 minutes or more on CPU. "
                    "solvent='implicit' runs the quick GBn2 alternative instead "
                    f"({_d('equilibration', 'implicit', 'stages', -1, 'duration_ps'):g} ps NVT, no water). "
                    "Ligands (explicit solvent only): give posed ligands as ligand_refs (e.g. vina_dock's "
                    "pose_sdf_ref, with its receptor_ref as structure_ref, or prepare_crystal_ligand's sdf_ref "
                    "for a ligand in the structure), or keep a crystal ligand that has a CCD code with "
                    "crystal_ligands on a structure fetched with keep_ligands=true. A ligand without a CCD code "
                    "(LIG, UNL, an uploaded co-crystal) goes through prepare_crystal_ligand; never write a "
                    "SMILES for it. They are parametrized with "
                    f"OpenFF Sage ({_d('prep', 'forcefield', 'small_molecule')}) and "
                    f"{_d('prep', 'ligand', 'charge_method').upper()} charges (charge_method='am1bcc' for "
                    "AM1-BCC: minutes per drug-sized ligand), protonation as given, restrained with the protein, and "
                    "checked for staying in the pocket. Other heterogens and ions in the input are removed and "
                    "reported. "
                    "Outputs: topology (pdb) and trajectory (dcd) of the protein, an energy/density log "
                    "(csv), the whole equilibrated system (pdb with its box) and an OpenMM state (xml). "
                    "Tell the user the job's estimated time; a CPU-fallback warning means slower, "
                    "not broken. Check on it later with job_status, once -- not in a loop. "
                    "Jobs and their results are ephemeral: they end with the session and are "
                    "cleared when Aevom is redeployed, so ask the user before a run of more than "
                    "about an hour. The same request twice returns the running job."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_ref": {
                            "type": "string",
                            "description": "Protein structure (a pdb reference, e.g. from fetch_and_clean_pdb).",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "solvent": {
                            "type": "string",
                            "enum": list(SOLVENT_MODELS),
                            "description": (
                                f"'{_d('solvent', 'model')}' (default) or 'implicit' (GBn2: much faster, "
                                "less realistic, NVT only)."
                            ),
                        },
                        "duration_ps": {
                            "type": "number",
                            "description": (
                                "Length of the recorded (last) stage in picoseconds: the free NPT stage "
                                f"(default {_d('equilibration', 'explicit', 'stages', -1, 'duration_ps'):g}) "
                                "in explicit solvent, the NVT stage "
                                f"(default {_d('equilibration', 'implicit', 'stages', -1, 'duration_ps'):g}) "
                                "in implicit solvent."
                            ),
                        },
                        "ligand_refs": {
                            "type": "array", "items": {"type": "string"},
                            "description": (
                                "Posed ligands to simulate with the protein: sdf references with all hydrogens and "
                                "bond orders, in the receptor's frame (vina_dock's pose_sdf_ref)."
                            ),
                            "x-aevom-reference": {"data_type": "sdf"},
                        },
                        "crystal_ligands": {
                            "type": "array",
                            "items": {"type": "object", "properties": {
                                "resname": {"type": "string"}, "chain": {"type": "string"},
                                "resnum": {"type": "integer"},
                                "template_ref": {"type": "string", "x-aevom-reference": {"data_type": ["sdf", "smiles"]}},
                            }, "required": ["resname"]},
                            "description": (
                                "Ligands already in structure_ref (fetch_and_clean_pdb with keep_ligands=true), by "
                                "residue name (and chain/resnum to pick one copy). Bond orders come from the PDB's "
                                "chemical component dictionary, or from template_ref (a stored sdf_ or smiles_ "
                                "of the same compound, e.g. from the user); hydrogens are added. For a residue "
                                "with no CCD code, use prepare_crystal_ligand and ligand_refs instead."
                            ),
                        },
                        "charge_method": {
                            "type": "string", "enum": ["nagl", "am1bcc"],
                            "description": (
                                f"Ligand partial charges: '{_d('prep', 'ligand', 'charge_method')}' (default, under "
                                "a second) or 'am1bcc' (AmberTools, minutes for a drug-sized ligand)."
                            ),
                        },
                        "protonation_method": {
                            "type": "string", "enum": ["pdbfixer", "propka"],
                            "description": (
                                "Protein protonation model: 'pdbfixer' (default standard pKa) or 'propka' "
                                "(PROPKA3 structure-aware pKa shifts for catalytic Asp/Glu/His/Cys/Lys)."
                            ),
                        },
                        "flip_sidechains": {
                            "type": "boolean",
                            "description": "Use AmberTools reduce to optimize Asn/Gln/His sidechain flips.",
                        },
                        "keep_metals": {
                            "type": "boolean",
                            "description": "Retain structural Mg/Zn/Ca/Mn/Fe ions with coordination restraints.",
                        },
                        "keep_pocket_waters_within_nm": {
                            "type": "number",
                            "description": "Retain crystallographic waters within this distance (nm) of bound ligands.",
                        },
                        "cap_termini": {
                            "type": "boolean",
                            "description": "Detect missing internal chain breaks and record/apply terminal capping.",
                        },
                        "allow_cpu": {
                            "type": "boolean",
                            "description": (
                                "Run explicit solvent even though no GPU is available (45 minutes or more for "
                                "a small protein). Set it only after the user has agreed to wait."
                            ),
                        },
                        "parameters": {
                            "type": "object",
                            "description": (
                                "Optional partial override of the MD defaults (see md_get_defaults for "
                                'every key), e.g. {"integrator": {"temperature_k": 310}} or '
                                '{"output": {"trajectory_interval_ps": 5}}. Unknown keys are refused.'
                            ),
                        },
                        "seed": {
                            "type": "integer",
                            "description": "Random seed for reproducibility (default: random, and recorded).",
                        },
                        "description": {
                            "type": "string",
                            "description": "Short description for the stored artifacts.",
                        },
                    },
                    "required": ["structure_ref"],
                },
            },
        }

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        structure_ref = arguments.get("structure_ref") or ""
        if not structure_ref:
            raise BackgroundSubmitError("structure_ref is required.", invalid_arguments=True)
        if not structure_ref.startswith("pdb_"):
            raise BackgroundSubmitError(
                f"structure_ref must be a pdb reference, not '{structure_ref}'. "
                "Use fetch_and_clean_pdb to get one.",
                invalid_arguments=True,
            )
        if self._storage is None:
            raise BackgroundSubmitError("Storage is not available, so the structure cannot be read.")
        try:
            structure = (await self._storage.retrieve(structure_ref)).decode("utf-8")
        except (InvalidReferenceError, ArtifactNotFoundError):
            raise BackgroundSubmitError(
                f"No structure '{structure_ref}' in this session. Use fetch_and_clean_pdb first.",
                invalid_arguments=True,
            )

        parameters = self._parameters_with_solvent(arguments)
        if arguments.get("charge_method"):
            if arguments["charge_method"] not in ("nagl", "am1bcc"):
                raise BackgroundSubmitError("charge_method must be 'nagl' or 'am1bcc'.", invalid_arguments=True)
            prep = dict(parameters.get("prep") or {})
            prep["ligand"] = {**(prep.get("ligand") or {}), "charge_method": arguments["charge_method"]}
            parameters["prep"] = prep
        for prep_key in (
            "protonation_method",
            "flip_sidechains",
            "keep_metals",
            "keep_pocket_waters_within_nm",
            "cap_termini",
        ):
            if arguments.get(prep_key) is not None:
                prep = dict(parameters.get("prep") or {})
                prep[prep_key] = arguments[prep_key]
                parameters["prep"] = prep
        solvent = (parameters.get("solvent") or {}).get("model") or _d("solvent", "model")
        ligands = await self._ligands(arguments, structure)
        if ligands and solvent != "explicit":
            raise BackgroundSubmitError("Protein-ligand systems need explicit solvent; implicit solvent with ligands "
                                        "is not supported.", invalid_arguments=True)
        if solvent == "explicit" and not arguments.get("allow_cpu"):
            await self._refuse_explicit_without_a_gpu()

        body: dict[str, Any] = {
            "job_type": self.job_type,
            "structure_pdb": structure,
            "max_trajectory_bytes": MD_ARTIFACT_MAX_BYTES if self._storage.blobs is None else BLOB_TRAJECTORY_MAX_BYTES,
        }
        if ligands:
            body["ligands"] = ligands
        for key in ("duration_ps", "seed"):
            if arguments.get(key) is not None:
                body[key] = arguments[key]
        if parameters:
            body["parameters"] = parameters
        try:
            async with self._client(timeout=60.0) as client:
                response = await client.post("/jobs", json=body)
        except httpx.HTTPError as exc:
            raise BackgroundSubmitError(f"The MD service is unreachable: {exc}")
        if response.status_code == 422:
            raise BackgroundSubmitError(_detail(response), invalid_arguments=True)
        if response.status_code >= 400:
            raise BackgroundSubmitError(f"The MD service refused the job: {_detail(response)}")

        job = response.json()
        message = f"Equilibrating {structure_ref}: {_describe_protocol(job.get('resolved_parameters') or {})}"
        position = job.get("queue_position", -1)
        if position and position > 0:
            message += f" It is queued behind {position} other job(s)."
        return SubmittedJob(
            upstream_id=job["id"],
            message=message,
            progress={"phase": "queued", "fraction": 0.0, "queue_position": position},
        )

    async def _ligands(self, arguments: dict[str, Any], structure: str) -> list[dict[str, Any]]:
        """The md service's ligand specs: posed SDFs from storage, crystal residues with CCD SMILES."""
        specs: list[dict[str, Any]] = []
        for ref in arguments.get("ligand_refs") or []:
            if not str(ref).startswith("sdf_"):
                raise BackgroundSubmitError(f"ligand_refs must be sdf references (e.g. a vina_dock pose_sdf_ref), "
                                            f"not '{ref}'.", invalid_arguments=True)
            try:
                sdf, metadata = await retrieve_molecule_with_metadata(self._storage, ref)
            except MultiRecordError as exc:
                raise BackgroundSubmitError(str(exc), invalid_arguments=True)
            except (InvalidReferenceError, ArtifactNotFoundError):
                raise BackgroundSubmitError(f"No ligand '{ref}' in this session.", invalid_arguments=True)
            specs.append({"sdf": sdf.decode("utf-8"), "name": (metadata or {}).get("name") or ref})
        for crystal in arguments.get("crystal_ligands") or []:
            if not isinstance(crystal, dict) or not crystal.get("resname"):
                raise BackgroundSubmitError("Each crystal_ligands entry needs resname (and chain, resnum to pick "
                                            "one copy).", invalid_arguments=True)
            if crystal.get("smiles"):
                raise BackgroundSubmitError(
                    "crystal_ligands takes template_ref (a stored sdf_ or smiles_ reference), not a SMILES string. "
                    "For a ligand without a CCD code, call prepare_crystal_ligand on the structure and pass its "
                    "sdf_ref in ligand_refs.", invalid_arguments=True)
            spec = {key: crystal[key] for key in ("resname", "chain", "resnum", "name") if crystal.get(key)}
            if crystal.get("template_ref"):
                try:
                    template = await retrieve_molecule(self._storage, crystal["template_ref"])
                except MultiRecordError as exc:
                    raise BackgroundSubmitError(str(exc), invalid_arguments=True)
                except (InvalidReferenceError, ArtifactNotFoundError):
                    raise BackgroundSubmitError(f"No template '{crystal['template_ref']}' in this session.",
                                                invalid_arguments=True)
                spec["template"] = template.decode("utf-8")
            else:
                from api.tools.rcsb import RcsbSearchError, ccd_smiles

                try:
                    spec["template"] = await ccd_smiles(spec["resname"])
                except RcsbSearchError as exc:
                    raise BackgroundSubmitError(
                        f"No SMILES for {spec['resname']} from the PDB's chemical component dictionary ({exc}). "
                        "Call prepare_crystal_ligand on the structure and pass its sdf_ref in ligand_refs; it "
                        "reads the ligand from the structure's own hydrogens or asks for the compound.",
                        invalid_arguments=True)
            specs.append(spec)
        if not specs and _looks_docked(structure):
            raise BackgroundSubmitError(
                "This structure is a docking complex (the ligand is a bare UNL residue without hydrogens or bond "
                "orders), so its ligand cannot be simulated from it. Pass the docking result's receptor_ref as "
                "structure_ref and its pose_sdf_ref in ligand_refs.", invalid_arguments=True)
        return specs

    @staticmethod
    def _parameters_with_solvent(arguments: dict[str, Any]) -> dict[str, Any]:
        parameters = dict(arguments.get("parameters") or {})
        solvent = arguments.get("solvent")
        if solvent is None:
            return parameters
        if solvent not in SOLVENT_MODELS:
            raise BackgroundSubmitError(f"solvent must be 'explicit' or 'implicit', not '{solvent}'.",
                                        invalid_arguments=True)
        section = dict(parameters.get("solvent") or {})
        if section.get("model", solvent) != solvent:
            raise BackgroundSubmitError(
                f"solvent='{solvent}' contradicts parameters.solvent.model='{section['model']}'; give one.",
                invalid_arguments=True,
            )
        parameters["solvent"] = {**section, "model": solvent}
        return parameters

    async def _refuse_explicit_without_a_gpu(self) -> None:
        """Explicit solvent on CPU takes 45 minutes or more; the user should choose that, not stumble into it."""
        try:
            async with self._client(timeout=30.0) as client:
                response = await client.get("/info")
            response.raise_for_status()
            gpu = response.json().get("gpu")
        except (httpx.HTTPError, ValueError):
            return  # the submission itself will report an unreachable service
        if gpu:
            return
        raise BackgroundSubmitError(
            "No GPU is available to the MD service, so this explicit-solvent run would use the CPU: about 45 "
            "minutes for ubiquitin (12,000 atoms with its water), and hours for larger proteins. Ask the user "
            "whether to wait (then call again with allow_cpu=true) or to run solvent='implicit' instead, "
            "which takes a few minutes on CPU.",
            invalid_arguments=True,
        )

    async def poll(self, upstream_id: str) -> JobPoll:
        async with self._client(timeout=10.0) as client:
            response = await client.get(f"/jobs/{upstream_id}")
        if response.status_code == 404:
            return JobPoll(status="missing")
        response.raise_for_status()
        job = response.json()
        progress = dict(job.get("progress") or {})
        if job.get("queue_position", -1) >= 0:
            progress["queue_position"] = job["queue_position"]
        return JobPoll(
            status=job["status"],
            progress=progress,
            warnings=job.get("warnings") or [],
            error=job.get("error"),
            details={
                "resolved_parameters": job.get("resolved_parameters"),
                "seed": job.get("seed"),
                "result": job.get("result") or {},
                "openmm_version": job.get("openmm_version"),
                "engine": job.get("engine"),
                "cupotential_version": job.get("cupotential_version"),
            },
        )

    async def cancel(self, upstream_id: str) -> None:
        async with self._client(timeout=10.0) as client:
            response = await client.post(f"/jobs/{upstream_id}/cancel")
        if response.status_code != 404:
            response.raise_for_status()

    async def latest_frame(self, upstream_id: str) -> Optional[str]:
        """The job's most recent frame as PDB, or None if it has none yet."""
        async with self._client(timeout=15.0) as client:
            response = await client.get(f"/jobs/{upstream_id}/latest-frame")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.text

    async def collect(self, job: dict[str, Any], storage, poll: JobPoll) -> dict[str, Any]:
        upstream_id = job["upstream_job_id"]
        arguments = job.get("arguments") or {}
        structure_ref = arguments.get("structure_ref")
        run = poll.details.get("result", {})
        provenance = ArtifactProvenance(
            source_tool=self.name,
            tool_version=engine_version(poll.details),
            input_refs=[structure_ref] if structure_ref else [],
            parameters={
                "resolved_parameters": poll.details.get("resolved_parameters"),
                "seed": poll.details.get("seed"),
                "platform": run.get("platform"),
                "device": run.get("device"),
                "engine": run.get("engine"),
                "forcefield": run.get("forcefield"),
                "preparation": run.get("preparation"),
            },
        ).to_dict()
        common = {
            "job_id": job["id"],
            "job_type": self.job_type,
            "atoms": run.get("atoms"),
            "frames": run.get("frames"),
            "provenance": provenance,
        }
        label = arguments.get("description") or f"MDeq of {structure_ref}"
        descriptions = {
            "topology": f"{label}: topology of the trajectory (first recorded frame)",
            "trajectory": f"{label}: trajectory, {run.get('frames')} frames of {run.get('trajectory_atoms')} atoms",
            "state": f"{label}: energies, temperature and density",
            "system": f"{label}: equilibrated system, {run.get('atoms')} atoms with its box",
            "checkpoint": f"{label}: OpenMM state (positions, velocities, box) to continue from",
        }
        metadata = {
            "topology": {**common, "role": "md_topology", "atoms": run.get("trajectory_atoms")},
            "trajectory": {**common, "role": "md_trajectory", "atoms": run.get("trajectory_atoms"),
                           "units": {"frame_interval": "ps"}},
            "state": {**common, "role": "md_state_log"},
            "system": {**common, "role": "md_system"},
            "checkpoint": {**common, "role": "md_checkpoint", "convergence": run.get("convergence")},
        }

        outputs = dict(OUTPUT_TYPES)
        if (run.get("preparation") or {}).get("ligands"):
            outputs["ligands"] = "sdf"
            descriptions["ligands"] = f"{label}: the ligands with their {self._charge_label(run)} partial charges"
            metadata["ligands"] = {**common, "role": "md_ligands"}
        if (run.get("preparation") or {}).get("has_prmtop"):
            outputs["prmtop"] = "text"
            descriptions["prmtop"] = f"{label}: AMBER prmtop topology (force-field charges & LJ for GIST)"
            metadata["prmtop"] = {**common, "role": "md_prmtop", "filename": "system.prmtop"}
        if storage.blobs is not None:
            refs = await self._upload_to_blob_store(upstream_id, storage, metadata, descriptions, outputs)
        else:
            refs = await self._download_and_store(upstream_id, storage, metadata, descriptions, outputs)
        await self._forget(upstream_id)

        return {
            "trajectory_format": "dcd",
            **_mdeq_frame_timing(poll.details.get("resolved_parameters") or {}),
            "ligands_ref": refs.get("ligands"),
            "prmtop_ref": refs.get("prmtop"),
            "topology_ref": refs["topology"],
            "trajectory_ref": refs["trajectory"],
            "state_ref": refs["state"],
            "system_ref": refs["system"],
            "checkpoint_ref": refs["checkpoint"],
            "artifact_refs": [refs[name] for name in outputs],
            "atoms": run.get("atoms"),
            "trajectory_atoms": run.get("trajectory_atoms"),
            "frames": run.get("frames"),
            "platform": run.get("platform"),
            "device": run.get("device"),
            "engine": run.get("engine"),
            "seed": poll.details.get("seed"),
            "forcefield": run.get("forcefield"),
            "preparation": run.get("preparation"),
            "convergence": run.get("convergence"),
        }

    @staticmethod
    def _charge_label(run: dict[str, Any]) -> str:
        methods = {ligand.get("charge_method") for ligand in (run.get("preparation") or {}).get("ligands") or []}
        return "/".join(sorted(m for m in methods if m)).upper() or "stored"

    @staticmethod
    def _output_metadata(name: str, refs: dict[str, str], metadata: dict[str, dict]) -> dict[str, Any]:
        """The trajectory and the system point at the topology they need; the checkpoint at the system and ligands."""
        if name == "trajectory":
            return {**metadata[name], "topology_ref": refs["topology"]}
        if name == "checkpoint":
            return {**metadata[name], "system_ref": refs["system"], "ligands_ref": refs.get("ligands")}
        return metadata[name]

    async def _upload_to_blob_store(self, upstream_id, storage, metadata, descriptions,
                                    outputs: Optional[dict[str, str]] = None) -> dict[str, str]:
        """The md service PUTs each output to a presigned URL; only the catalogue rows are written here."""
        outputs = outputs or OUTPUT_TYPES
        refs = {name: storage.new_reference(dtype) for name, dtype in outputs.items()}
        sizes = await self._upload(upstream_id, storage, refs)
        for name in ("topology", "system", "ligands", "prmtop", "trajectory", "state", "checkpoint"):
            if name not in refs:
                continue
            await storage.register_blob(
                refs[name], outputs[name], sizes[name],
                metadata=self._output_metadata(name, refs, metadata),
                description=descriptions[name],
            )
        return refs

    async def _upload(self, upstream_id: str, storage, refs: dict[str, str]) -> dict[str, int]:
        """Have the md service PUT the named outputs to these references' blob keys; returns their sizes."""
        urls = {name: storage.blobs.presign_put(storage.blob_key(ref), expires_s=UPLOAD_URL_TTL_S)
                for name, ref in refs.items()}
        async with self._client(timeout=httpx.Timeout(60.0, read=900.0)) as client:
            response = await client.post(f"/jobs/{upstream_id}/upload", json={"urls": urls})
        if response.status_code >= 300:
            raise RuntimeError(f"The md service could not upload the outputs: {_detail(response)}")
        return response.json()["sizes"]

    async def _forget(self, upstream_id: str) -> None:
        """Free the md service's copy once the outputs are stored; it prunes old jobs anyway."""
        try:
            async with self._client(timeout=30.0) as client:
                await client.delete(f"/jobs/{upstream_id}")
        except httpx.HTTPError as exc:
            logger.info("Could not free md job %s: %s", upstream_id, exc)

    @property
    def resumable(self) -> bool:
        return True

    async def resume(self, job: dict[str, Any], storage) -> Optional[SubmittedJob]:
        """An MDeq is short: run it again from the start, with the same request."""
        return await self.submit(job.get("arguments") or {})

    async def _download_and_store(self, upstream_id, storage, metadata, descriptions,
                                  outputs: Optional[dict[str, str]] = None) -> dict[str, str]:
        """No blob store: fetch the outputs and keep them in the database (size caps apply)."""
        types = outputs or OUTPUT_TYPES
        contents: dict[str, bytes] = {}
        async with self._client(timeout=120.0) as client:
            for name in types:
                response = await client.get(f"/jobs/{upstream_id}/outputs/{name}")
                response.raise_for_status()
                contents[name] = response.content
        refs: dict[str, str] = {}
        # Topology, system and ligands first: the trajectory and the checkpoint name them.
        for name in ("topology", "system", "ligands", "prmtop", "trajectory", "state", "checkpoint"):
            if name not in types:
                continue
            refs[name] = await storage.store(
                types[name], contents[name], metadata=self._output_metadata(name, refs, metadata),
                description=descriptions[name],
            )
        return refs


class MDSimulateTool(MDEquilibrateTool):
    """MDsm: production MD continuing from a finished (or still running) MDeq.

    The md service writes the trajectory in chunks; each finished chunk is
    stored while the run goes on (``collect_partial``), with the State at its
    end as the point the job resumes from if the service loses it.
    """

    store: Optional[JobStore] = None

    @property
    def name(self) -> str:
        return "md_simulate"

    @property
    def job_type(self) -> str:
        return "MDsm"

    @property
    def summary_template(self) -> str:
        return "Starting a production MD run..."

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Production molecular dynamics (MDsm) as a background job, continuing an equilibration "
                    "from md_equilibrate. Give the MDeq's job id -- even while it is still running; this "
                    "job then waits for it -- or the openmm_state reference it produced. Default: "
                    f"{_d('production', 'duration_ns'):g} ns of NPT at "
                    f"{_d('production', 'timestep_fs'):g} fs, the whole system recorded every "
                    f"{_d('production', 'trajectory_interval_ps'):g} ps as XTC, in "
                    f"{_d('production', 'chunk_ns'):g} ns chunks that are stored as each one finishes (usable "
                    "from python_execute while the run continues). About 35 minutes per 100 ns on the GPU for "
                    "a 24k-atom solvated protein (3x longer without cuPotential): ask the user before starting "
                    "a long run. On CPU the job measures its own "
                    "speed and stops within a minute if it would take longer than "
                    f"{_d('platform', 'cpu_long_run_threshold_hours'):g} h, unless allow_cpu_long_run is set "
                    "(only with the user's agreement). If the MD service restarts, the job resumes from its "
                    "last stored chunk. When it finishes, a playback copy (protein only, imaged, superposed, "
                    f"at most {_d('viewing', 'max_frames'):,} frames) plays from the Task strip. Results are ephemeral: they end with "
                    "the session. Check on it with job_status, once -- not in a loop."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mdeq_job_id": {"type": "string",
                                        "description": "The md_equilibrate job to continue (finished or running)."},
                        "checkpoint_ref": {
                            "type": "string",
                            "description": "Or: an openmm_state reference from a finished MDeq.",
                            "x-aevom-reference": {"data_type": "openmm_state"},
                        },
                        "duration_ns": {"type": "number", "description": (
                            f"Simulated time in ns (default {_d('production', 'duration_ns'):g}).")},
                        "trajectory_interval_ps": {"type": "number", "description": (
                            f"One frame every this many ps (default {_d('production', 'trajectory_interval_ps'):g}"
                            "). Smaller means more frames and more storage: the whole system of a small protein is "
                            "about 4 MB per 1,000 atoms per 1,000 frames.")},
                        "restraint": {
                            "type": "string",
                            "enum": ["none", "heavy_solute", "backbone"],
                            "description": (
                                "Hold atoms near where the equilibration left them. Default none, which is "
                                "right for watching a structure move: a restrained run cannot tell you "
                                "whether a pose is stable, because it is holding the pose. Set "
                                "'heavy_solute' when the protein is scenery rather than subject and only "
                                "the solvent should move -- a hydration-site analysis is the case that "
                                "needs it."
                            ),
                        },
                        "restraint_k_kj_mol_nm2": {"type": "number", "description": (
                            "Restraint strength, needed when restraint is set. The force is k*d^2 with no "
                            "1/2 factor, so this is an effective 2k by the usual convention; 1000 is the "
                            "value the equilibration's first stage uses.")},
                        "hydration_center_a": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": (
                                "Turn on hydration-site analysis around this point, [x, y, z] in angstrom "
                                "in the frame of the structure md_equilibrate was given (a docking box "
                                "centre on that structure works; it is carried into the equilibrated "
                                "frame by superposition, since the protein drifts while equilibrating). The run "
                                "then writes a hydration_sites_ref: every site it found, with how much of "
                                "the run each was occupied and which residues it hydrogen-bonded to. "
                                "Needs the whole system recorded, and wants a restraint. Choose the "
                                "thresholds afterwards with conserved_waters, not here."
                            ),
                        },
                        "hydration_radius_a": {"type": "number", "description": (
                            "How far from hydration_center_a to look for sites, in angstrom (default 8).")},
                        "parameters": {"type": "object", "description": (
                            "Optional partial override of the production defaults (see md_get_defaults), e.g. "
                            '{"production": {"trajectory_atoms": "solute"}} to record only the protein.')},
                        "seed": {"type": "integer", "description": "Random seed (default: random, and recorded)."},
                        "allow_cpu_long_run": {"type": "boolean", "description": (
                            "Let a CPU run go on past the time limit. Only after the user has agreed to wait.")},
                        "description": {"type": "string", "description": "Short description for the artifacts."},
                    },
                },
            },
        }

    def _store(self) -> JobStore:
        if self.store is None:
            self.store = SqlJobStore()
        return self.store

    async def _mdeq_job(self, job_id: str, session_id: Optional[str]) -> dict[str, Any]:
        job = await self._store().get(job_id)
        if job is None or job.get("session_id") != session_id or job.get("job_type") != "MDeq":
            raise BackgroundSubmitError(f"No MDeq job '{job_id}' in this session.", invalid_arguments=True)
        return job

    async def dependency(self, arguments: dict[str, Any], session_id: Optional[str]) -> Optional[str]:
        if self._storage is not None and self._storage.blobs is None:
            raise BackgroundSubmitError(
                "Production runs need the object store for their trajectory, and this deployment keeps "
                "artifacts in the database only (AEVOM_BLOB_BACKEND=db)."
            )
        job_id = arguments.get("mdeq_job_id")
        if not job_id:
            if not arguments.get("checkpoint_ref"):
                raise BackgroundSubmitError("Give mdeq_job_id or checkpoint_ref.", invalid_arguments=True)
            return None
        job = await self._mdeq_job(job_id, session_id)
        if job["status"] == "completed":
            return None
        if job["status"] in ("pending", "queued_upstream", "running"):
            return job["id"]
        raise BackgroundSubmitError(
            f"MDeq job {job_id} did not complete ({job['status']}: {job.get('error')}); equilibrate again first.",
            invalid_arguments=True,
        )

    async def _request(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """The md service request for this MDsm, and the inputs it was built from."""
        storage = self._storage
        if storage is None:
            raise BackgroundSubmitError("Storage is not available, so the equilibrated system cannot be read.")
        checkpoint_ref = arguments.get("checkpoint_ref")
        if not checkpoint_ref:
            mdeq = await self._mdeq_job(arguments.get("mdeq_job_id") or "", self._session_id)
            checkpoint_ref = (mdeq.get("result") or {}).get("checkpoint_ref")
        try:
            state_xml, metadata = await storage.retrieve_with_metadata(checkpoint_ref or "")
            system_pdb = await storage.retrieve(metadata.get("system_ref") or "")
        except (InvalidReferenceError, ArtifactNotFoundError):
            raise BackgroundSubmitError(
                f"No equilibrated state '{checkpoint_ref}' (with its system) in this session; run "
                "md_equilibrate first.", invalid_arguments=True,
            )
        resolved = ((metadata.get("provenance") or {}).get("parameters") or {}).get("resolved_parameters") or {}
        parameters = {key: resolved[key] for key in ("prep", "solvent", "system", "integrator", "barostat")
                      if key in resolved}
        ligands_sdf = None
        if metadata.get("ligands_ref"):
            try:
                ligands_sdf = (await storage.retrieve(metadata["ligands_ref"])).decode("utf-8")
            except (InvalidReferenceError, ArtifactNotFoundError):
                raise BackgroundSubmitError(f"The equilibrated system's ligands ({metadata['ligands_ref']}) are no "
                                            "longer in this session; equilibrate again.", invalid_arguments=True)
        center_nm = await _hydration_center_nm(arguments, metadata, system_pdb, storage)
        parameters = _deep_merge(parameters, _production_overrides(arguments, center_nm))
        parameters = _deep_merge(parameters, arguments.get("parameters") or {})
        remaining = await storage.remaining_quota()
        body: dict[str, Any] = {
            "job_type": self.job_type,
            "structure_pdb": system_pdb.decode("utf-8"),
            "state_xml": state_xml.decode("utf-8"),
            "parameters": parameters,
            "allow_cpu_long_run": bool(arguments.get("allow_cpu_long_run")),
            **({"ligands_sdf": ligands_sdf} if ligands_sdf else {}),
            "max_trajectory_bytes": min(BLOB_TRAJECTORY_MAX_BYTES, remaining) if remaining is not None
            else BLOB_TRAJECTORY_MAX_BYTES,
        }
        for key in ("duration_ns", "trajectory_interval_ps", "seed"):
            if arguments.get(key) is not None:
                body[key] = arguments[key]
        return body, {"checkpoint_ref": checkpoint_ref, "system_ref": metadata.get("system_ref"),
                      "ligands_ref": metadata.get("ligands_ref")}

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            async with self._client(timeout=120.0) as client:
                response = await client.post("/jobs", json=body)
        except httpx.HTTPError as exc:
            raise BackgroundSubmitError(f"The MD service is unreachable: {exc}")
        if response.status_code == 422:
            raise BackgroundSubmitError(_detail(response), invalid_arguments=True)
        if response.status_code >= 400:
            raise BackgroundSubmitError(f"The MD service refused the job: {_detail(response)}")
        return response.json()

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        body, inputs = await self._request(arguments)
        job = await self._post(body)
        production = (job.get("resolved_parameters") or {}).get("production") or {}
        message = (
            f"Production run from {inputs['checkpoint_ref']}: {production.get('duration_ns')} ns of "
            f"{production.get('ensemble')} at {production.get('timestep_fs')} fs, {production.get('trajectory_atoms')} "
            f"atoms every {production.get('trajectory_interval_ps')} ps, stored in "
            f"{production.get('chunk_ns')} ns chunks as they finish."
        )
        position = job.get("queue_position", -1)
        if position and position > 0:
            message += f" It is queued behind {position} other job(s)."
        return SubmittedJob(upstream_id=job["id"], message=message,
                            progress={"phase": "queued", "fraction": 0.0, "queue_position": position})

    async def resume(self, job: dict[str, Any], storage) -> Optional[SubmittedJob]:
        result = job.get("result") or {}
        point = result.get("resume") or {}
        body, _ = await self._request(job.get("arguments") or {})
        if not point.get("state_ref"):
            submitted = await self._post(body)
            return SubmittedJob(upstream_id=submitted["id"], message="started again from the equilibrated state",
                                progress={"phase": "queued", "fraction": 0.0})
        body["state_xml"] = (await storage.retrieve(point["state_ref"])).decode("utf-8")
        body["resume_from"] = {
            "start_chunk": int(point["chunk_index"]) + 1,
            "start_step": int(point["end_step"]),
            "earlier_chunks": {name: storage.presign_get(ref, expires_s=6 * 3600)
                               for name, ref in (result.get("chunk_refs") or {}).items()},
        }
        submitted = await self._post(body)
        return SubmittedJob(
            upstream_id=submitted["id"],
            message=f"continuing from {float(point['end_time_ps']) / 1000:g} ns (after {point['name']})",
            progress={"phase": "queued", "fraction": 0.0},
        )

    def _chunk_metadata(self, job: dict[str, Any], chunk: dict[str, Any], topology_ref: Optional[str],
                        role: str) -> dict[str, Any]:
        return {"job_id": job["id"], "job_type": self.job_type, "role": role, "chunk": chunk["index"],
                "end_time_ps": chunk.get("end_time_ps"), "frames": chunk.get("frames"),
                "topology_ref": topology_ref, "units": {"time": "ps"}}

    async def collect_partial(self, job: dict[str, Any], storage, poll: JobPoll) -> Optional[dict[str, Any]]:
        result = dict(job.get("result") or {})
        stored = dict(result.get("chunk_refs") or {})
        logs = dict(result.get("chunk_logs") or {})
        finished = [c for c in poll.progress.get("chunks") or [] if c["name"] not in stored]
        if not finished:
            return None
        upstream_id = job["upstream_job_id"]
        label = (job.get("arguments") or {}).get("description") or f"MDsm {job['id'][:8]}"
        topology_ref = result.get("recorded_topology_ref")
        if not topology_ref:
            topology_ref = storage.new_reference("pdb")
            sizes = await self._upload(upstream_id, storage, {"topology": topology_ref})
            await storage.register_blob(topology_ref, "pdb", sizes["topology"],
                                        metadata={"job_id": job["id"], "job_type": self.job_type,
                                                  "role": "md_topology"},
                                        description=f"{label}: topology of the recorded atoms")
        point = dict(result.get("resume") or {})
        for chunk in sorted(finished, key=lambda c: c["index"]):
            name = chunk["name"]
            refs = {name: storage.new_reference("xtc"), f"{name}_state": storage.new_reference("openmm_state"),
                    f"{name}_log": storage.new_reference("csv")}
            sizes = await self._upload(upstream_id, storage, refs)
            types = {name: "xtc", f"{name}_state": "openmm_state", f"{name}_log": "csv"}
            roles = {name: "md_trajectory_chunk", f"{name}_state": "md_resume_state", f"{name}_log": "md_state_log"}
            what = {name: f"trajectory chunk {chunk['index']} (to {chunk.get('end_time_ps')} ps)",
                    f"{name}_state": f"state after chunk {chunk['index']} (resume point)",
                    f"{name}_log": f"energies and density, chunk {chunk['index']}"}
            for output, ref in refs.items():
                await storage.register_blob(ref, types[output], sizes[output],
                                            metadata=self._chunk_metadata(job, chunk, topology_ref, roles[output]),
                                            description=f"{label}: {what[output]}")
            stored[name] = refs[name]
            logs[name] = refs[f"{name}_log"]
            if point.get("state_ref"):
                await storage.delete(point["state_ref"])
            point.update({"chunk_index": chunk["index"], "name": name, "state_ref": refs[f"{name}_state"],
                          "end_step": chunk["end_step"], "end_time_ps": chunk.get("end_time_ps")})
        return {"chunk_refs": stored, "chunk_logs": logs, "recorded_topology_ref": topology_ref, "resume": point,
                "chunks_stored": len(stored), "chunk_count": poll.progress.get("chunk_count")}

    async def collect(self, job: dict[str, Any], storage, poll: JobPoll) -> dict[str, Any]:
        partial = await self.collect_partial(job, storage, poll) or {}
        result = {**(job.get("result") or {}), **partial}
        upstream_id = job["upstream_job_id"]
        run = poll.details.get("result", {})
        label = (job.get("arguments") or {}).get("description") or f"MDsm {job['id'][:8]}"
        refs = {"viewing_topology": storage.new_reference("pdb"), "viewing": storage.new_reference("xtc"),
                "checkpoint": storage.new_reference("openmm_state")}
        if run.get("ligands"):
            refs["ligands"] = storage.new_reference("sdf")
        if run.get("hydration_sites") is not None:
            refs["hydration"] = storage.new_reference("json")
        sizes = await self._upload(upstream_id, storage, refs)
        common = {"job_id": job["id"], "job_type": self.job_type}
        system_ref = result.get("system_ref")
        if not system_ref:
            checkpoint_arg = (job.get("arguments") or {}).get("checkpoint_ref")
            if checkpoint_arg:
                try:
                    cp_meta = await storage.describe(checkpoint_arg)
                    system_ref = (cp_meta.get("metadata") or {}).get("system_ref")
                except Exception:
                    system_ref = None
        if "hydration" in refs:
            await storage.register_blob(
                refs["hydration"], "json", sizes["hydration"],
                metadata={**common, "role": "md_hydration_sites", "system_ref": system_ref,
                          "sites": run.get("hydration_sites"), "frames": run.get("hydration_frames")},
                description=f"{label}: {run.get('hydration_sites')} hydration site(s) over "
                            f"{run.get('hydration_frames')} frames")
        if "ligands" in refs:
            await storage.register_blob(refs["ligands"], "sdf", sizes["ligands"],
                                        metadata={**common, "role": "md_ligands"},
                                        description=f"{label}: the ligands at the end, with their partial charges")
        await storage.register_blob(refs["viewing_topology"], "pdb", sizes["viewing_topology"],
                                    metadata={**common, "role": "md_topology"},
                                    description=f"{label}: playback topology (protein)")
        await storage.register_blob(refs["viewing"], "xtc", sizes["viewing"],
                                    metadata={**common, "role": "md_trajectory", "topology_ref": refs["viewing_topology"],
                                              "stride": run.get("viewing_stride")},
                                    description=f"{label}: playback trajectory, {run.get('viewing_frames')} frames "
                                                f"(every {run.get('viewing_stride')} of {run.get('frames')})")
        await storage.register_blob(refs["checkpoint"], "openmm_state", sizes["checkpoint"],
                                    metadata={**common, "role": "md_checkpoint", "ligands_ref": refs.get("ligands")},
                                    description=f"{label}: final state (positions, velocities, box)")
        point = result.get("resume") or {}
        if point.get("state_ref"):
            await storage.delete(point["state_ref"])
            result["resume"] = {k: v for k, v in point.items() if k != "state_ref"}
        await self._forget(upstream_id)
        chunk_refs = result.get("chunk_refs") or {}
        return {
            **result,
            "trajectory_format": "xtc",
            **_mdsm_frame_timing(poll.details.get("resolved_parameters") or {}, run.get("viewing_stride")),
            "topology_ref": refs["viewing_topology"],
            "trajectory_ref": refs["viewing"],
            "checkpoint_ref": refs["checkpoint"],
            **({"system_ref": system_ref} if system_ref else {}),
            **({"hydration_sites_ref": refs["hydration"], "hydration_sites": run.get("hydration_sites")}
               if "hydration" in refs else {}),
            "ligands_ref": refs.get("ligands"),
            "ligands": run.get("ligands") or [],
            "artifact_refs": [result.get("recorded_topology_ref"), *chunk_refs.values(), *refs.values()],
            "atoms": run.get("atoms"),
            "trajectory_atoms": run.get("trajectory_atoms"),
            "frames": run.get("frames"),
            "viewing_frames": run.get("viewing_frames"),
            "viewing_stride": run.get("viewing_stride"),
            "platform": run.get("platform"),
            "device": run.get("device"),
            "engine": run.get("engine"),
            "engine_version": engine_version(poll.details),
            "seed": poll.details.get("seed"),
            "forcefield": run.get("forcefield"),
        }


def engine_version(details: dict[str, Any]) -> str:
    """What computed the run: OpenMM, and cuPotential when the md service ran the job on it."""
    version = f"OpenMM {details.get('openmm_version')}"
    if details.get("engine") == "cupotential":
        version += f" + cuPotential {details.get('cupotential_version')}"
    return version


def _mdeq_frame_timing(resolved: dict[str, Any]) -> dict[str, float]:
    """When the MDeq's recorded frames were taken: the last stage, one frame per interval."""
    model = (resolved.get("solvent") or {}).get("model")
    stages = ((resolved.get("equilibration") or {}).get(model) or {}).get("stages") or []
    interval = (resolved.get("output") or {}).get("trajectory_interval_ps")
    if not stages or not interval:
        return {}
    start = sum(float(stage.get("duration_ps") or 0) for stage in stages[:-1])
    return {"first_frame_ps": start + float(interval), "frame_interval_ps": float(interval)}


def _mdsm_frame_timing(resolved: dict[str, Any], stride: Any) -> dict[str, float]:
    """The playback copy keeps every ``stride``-th frame of the production run, from its first."""
    interval = (resolved.get("production") or {}).get("trajectory_interval_ps")
    if not interval:
        return {}
    return {"first_frame_ps": float(interval), "frame_interval_ps": float(interval) * int(stride or 1)}


def _looks_docked(structure: str) -> bool:
    """A vina_dock complex: the docked ligand is a UNL residue (no hydrogens beyond polar, no bond orders)."""
    return any(line.startswith("HETATM") and line[17:20] == "UNL" for line in structure.splitlines())


# The strength a hydration run is held at when the caller names none. Provisional:
# chosen against the 0.5 A site-deformation check the service reports, not taken
# from the literature, because this force is k*d^2 and Rudling's was written for Q.
HYDRATION_RESTRAINT_K = 1000.0
HYDRATION_RADIUS_A = 8.0


async def _hydration_center_nm(arguments: dict[str, Any], metadata: dict[str, Any], system_pdb: bytes,
                               storage) -> Optional[list[float]]:
    """``hydration_center_a``, moved from the equilibrated structure's frame into the system's.

    The caller knows the centre in the structure it gave md_equilibrate -- a
    docking box centre. The equilibration ends unrestrained, so the protein has
    drifted and turned by the time production starts; the point is carried
    across by a pocket superposition rather than used as given.
    """
    center = arguments.get("hydration_center_a")
    if center is None:
        return None
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        raise BackgroundSubmitError("hydration_center_a must be [x, y, z] in angstrom.", invalid_arguments=True)
    import numpy as np

    from api.graph.workflows.hydration import HydrationError, pocket_transform, protein_only
    from api.graph.workflows.pocket import parse_structure

    point = np.asarray(center, dtype=float)
    inputs = (metadata.get("provenance") or {}).get("input_refs") or []
    if not inputs:
        raise BackgroundSubmitError(
            "This equilibrated system does not record the structure it came from, so "
            "hydration_center_a cannot be placed in it; equilibrate again.",
            invalid_arguments=True)
    try:
        structure = parse_structure(await storage.retrieve(inputs[0]), "input")
        # Protein only: past 9,999 residues the solvent is numbered in hybrid-36,
        # which the parser refuses, and every system over ~30k atoms gets there.
        system = parse_structure(protein_only(system_pdb), "system")
        transform = pocket_transform(structure, system)
        # Refit on the pocket, now that the point is known in the system's frame.
        rough = transform.apply(point)
        transform = pocket_transform(structure, system, around=rough)
    except (InvalidReferenceError, ArtifactNotFoundError):
        raise BackgroundSubmitError(f"The equilibrated structure {inputs[0]} is no longer in this session.",
                                    invalid_arguments=True)
    except HydrationError as exc:
        raise BackgroundSubmitError(f"Could not place hydration_center_a: {exc}", invalid_arguments=True)
    return [round(float(v) / 10.0, 5) for v in transform.apply(point)]


def _production_overrides(arguments: dict[str, Any], center_nm: Optional[list[float]] = None) -> dict[str, Any]:
    """The named md_simulate arguments, as a partial production override.

    A hydration run gets a heavy-atom restraint unless one is named: an
    unrestrained hydration map averages over pocket shapes.
    """
    production: dict[str, Any] = {}
    restraint = arguments.get("restraint")
    if center_nm is not None:
        production["hydration"] = {
            "enabled": True,
            "center_nm": center_nm,
            "radius_nm": float(arguments.get("hydration_radius_a") or HYDRATION_RADIUS_A) / 10.0,
        }
        restraint = restraint or "heavy_solute"
    if restraint:
        production["restraint"] = restraint
        if restraint != "none":
            production["restraint_k_kj_mol_nm2"] = float(
                arguments.get("restraint_k_kj_mol_nm2") or HYDRATION_RESTRAINT_K)
    return {"production": production} if production else {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        merged[key] = _deep_merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) \
            else value
    return merged


class MDGetDefaultsTool(_MDServiceClient, ContainerTool):
    @property
    def name(self) -> str:
        return "md_get_defaults"

    @property
    def summary_template(self) -> str:
        return "Reading the MD defaults..."

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Show every molecular dynamics parameter and its default (services/md/md_defaults.yaml). "
                    "Any of them can be overridden through md_equilibrate's `parameters` argument "
                    "with a partial copy of this tree."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            async with self._client(timeout=10.0) as client:
                response = await client.get("/defaults")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return ToolResult.error(f"The MD service is unreachable: {exc}")
        return ToolResult.json_data(response.json()["defaults"])


def _describe_protocol(resolved: dict[str, Any]) -> str:
    solvent = resolved.get("solvent") or {}
    model = solvent.get("model", "?")
    temperature = (resolved.get("integrator") or {}).get("temperature_k", "?")
    stages = ((resolved.get("equilibration") or {}).get(model) or {}).get("stages") or []
    total = sum(float(s.get("duration_ps") or 0) for s in stages)
    names = " -> ".join(f"{s.get('name')} {s.get('duration_ps'):g} ps {s.get('ensemble')}" for s in stages
                        if isinstance(s.get("duration_ps"), (int, float)))
    if model == "explicit":
        explicit = solvent.get("explicit") or {}
        sizing = (f"{explicit.get('padding_nm')} nm padding" if explicit.get("sizing") == "padding"
                  else f"{explicit.get('sizing')} sizing")
        where = (f"explicit solvent ({explicit.get('box_shape')} box, {sizing}, "
                 f"{explicit.get('ionic_strength_molar')} M {explicit.get('positive_ion')}"
                 f"{explicit.get('negative_ion')})")
    else:
        where = f"implicit solvent ({(solvent.get('implicit') or {}).get('model', '?')})"
    return f"{total:g} ps in {where} at {temperature} K: {names}."


from api.jobs.formatting import (
    describe_chunks as _describe_chunks,
    describe_convergence as _describe_convergence,
    describe_job as _describe_job,
    describe_ligand_chunks as _describe_ligand_chunks,
    describe_preparation as _describe_preparation,
)


MAX_STATUS_WAIT_S = 60
STATUS_WAIT_POLL_S = 1.0
_FINISHED = ("completed", "failed", "cancelled")


SHOW_MODES = ("live", "play")
_VIEWABLE_JOB_TYPES = ("MDeq", "MDsm", "DockLib")


def _show_mode(job: dict[str, Any], show: str) -> tuple[Optional[str], str]:
    """What the viewer can actually show of the job, and what to tell the agent about it."""
    job_type = job.get("job_type")
    if job_type not in _VIEWABLE_JOB_TYPES:
        return None, "Only MD and DockLib jobs can be shown in the viewer."
    noun = "docked poses" if job_type == "DockLib" else "trajectory"
    status = job["status"]
    if status == "completed":
        if show == "live":
            return "play", f"The job has finished, so the viewer opens its {noun} instead of a live view."
        return "play", (
            "The viewer is showing the ranked docked poses."
            if job_type == "DockLib"
            else "The viewer is playing the trajectory."
        )
    if status == "running":
        if show == "play":
            return "live", f"The job is still running, so the viewer follows it live; review all {noun} once it finishes."
        return "live", "The viewer is following the job live."
    if status in _FINISHED:
        return None, f"The job {status}; there are no {noun} to show."
    return None, "The job has not started yet; ask to see it once it is running."


class _SessionJobTool(BaseTool):
    store: Optional[JobStore] = None

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    async def _owned_job(self, arguments: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[ToolResult]]:
        job_id = arguments.get("job_id") or ""
        if not job_id:
            return None, ToolResult.invalid_arguments("job_id is required.")
        if self.store is None:
            self.store = SqlJobStore()
        job = await self.store.get(job_id)
        if job is None or job.get("session_id") != self._session_id:
            return None, ToolResult.invalid_arguments(f"No job '{job_id}' in this session.")
        return job, None


class JobStatusTool(_SessionJobTool):
    """Status of a background job in the caller's session."""

    @property
    def name(self) -> str:
        return "job_status"

    @property
    def summary_template(self) -> str:
        return "Checking job {job_id}..."

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Report on a background job (e.g. a DockLib job started by dock_library or an "
                    "MDeq/MDsm job started by md_equilibrate/md_simulate): status, progress, speed, "
                    "warnings, and the artifact references once it has finished. "
                    "Call it when the user asks or when you need the result -- once, not in a loop; "
                    "the user already sees live progress in the Task strip. If the job is nearly done "
                    "and the user is waiting on it, wait_seconds lets the call wait (up to 60 s) for it "
                    "to change state. Jobs and their results last only as long as the session and are "
                    "cleared when Aevom is redeployed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "The job id the tool returned."},
                        "wait_seconds": {
                            "type": "integer", "minimum": 0, "maximum": MAX_STATUS_WAIT_S,
                            "description": "Wait up to this long for the job's status to change. Default 0.",
                        },
                        "show": {
                            "type": "string", "enum": list(SHOW_MODES),
                            "description": (
                                "Only when the user asks to see an MD or DockLib run: 'live' follows a running job "
                                "in the viewer, 'play' opens a finished MD trajectory or ranked DockLib poses. "
                                "Leave it out otherwise; the user can also click the job's chip."
                            ),
                        },
                    },
                    "required": ["job_id"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        job, error = await self._owned_job(arguments)
        if error is not None:
            return error
        try:
            wait_s = max(0.0, min(float(arguments.get("wait_seconds") or 0), MAX_STATUS_WAIT_S))
        except (TypeError, ValueError):
            return ToolResult.invalid_arguments("wait_seconds must be a number of seconds.")
        show = arguments.get("show") or None
        if show is not None and show not in SHOW_MODES:
            return ToolResult.invalid_arguments("show must be 'live' or 'play'.")
        deadline = time.monotonic() + wait_s
        status = job["status"]
        while job["status"] == status and job["status"] not in _FINISHED and time.monotonic() < deadline:
            await asyncio.sleep(min(STATUS_WAIT_POLL_S, max(0.0, deadline - time.monotonic())))
            job = await self.store.get(job["id"]) or job
        if job["status"] in _FINISHED and not job.get("notified_at"):
            # The agent has the news now; no [JOBS FINISHED] note for it next turn.
            await self.store.update(job["id"], notified_at=datetime.now(timezone.utc))
        metadata: dict[str, Any] = {
            "job_id": job["id"],
            "job_type": job.get("job_type"),
            "status": job["status"],
            "result": job.get("result"),
        }
        text = _describe_job(job)
        if show:
            mode, note = _show_mode(job, show)
            if mode:
                metadata["visualization_events"] = [
                    {"type": "visualize_trajectory", "job_id": job["id"], "mode": mode},
                ]
            text = f"{text}\n{note}"
        return ToolResult.text(text, metadata=metadata)


class JobCancelTool(_SessionJobTool):
    """Cancel a background job in the caller's session."""

    registry: Any = None

    @property
    def name(self) -> str:
        return "job_cancel"

    @property
    def summary_template(self) -> str:
        return "Cancelling job {job_id}..."

    def get_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Cancel a queued or running background job (e.g. a DockLib, MDeq, or MDsm job). "
                    "Only when the user asks to stop it, or to replace it with a different run. A "
                    "cancelled job keeps no outputs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"job_id": {"type": "string", "description": "The job id to cancel."}},
                    "required": ["job_id"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        job, error = await self._owned_job(arguments)
        if error is not None:
            return error
        from api.jobs.manager import cancel_background_job

        registry = self.registry
        if registry is None:
            from api.tools.registry import get_registry

            registry = get_registry()
        try:
            job = await cancel_background_job(job, self.store, registry)
        except Exception as exc:
            return ToolResult.error(f"Could not cancel job {job['id']}: {exc}")
        return ToolResult.text(_describe_job(job), metadata={"job_id": job["id"], "status": job["status"]})
