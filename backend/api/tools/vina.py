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

"""Autodock Vina tool for molecular docking.

This tool provides physics-based molecular docking using the Vina
containerized service to predict binding poses and affinities.
"""

import logging
import os
import tempfile
from typing import Any, Optional

from api.storage import (
    ArtifactNotFoundError,
    InvalidReferenceError,
    MultiRecordError,
    format_storage_message,
    retrieve_molecule,
)
from api.storage.envelope import ArtifactProvenance

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)


class VinaDockTool(ContainerTool):
    """Dock a ligand to a protein receptor using Autodock Vina.

    This tool performs physics-based molecular docking to predict
    binding poses and calculate binding affinities (kcal/mol).

    The tool:
    1. Retrieves receptor PDB and ligand SDF from storage
    2. Prepares both for docking (PDBQT format)
    3. Executes Vina docking with specified bounding box
    4. Stores the best docked pose and returns binding affinity

    Data Flow:
        Input: receptor_pdb_ref, ligand_sdf_ref, bounding box coordinates
        Output: Stores docked pose PDB, returns affinity score

    Example:
        vina_dock(
            receptor_pdb_ref="pdb_abc123",
            ligand_sdf_ref="sdf_xyz789",
            center_x=12.5,
            center_y=34.2,
            center_z=56.8,
            size_x=25.0,
            size_y=25.0,
            size_z=25.0
        )
    """

    @property
    def name(self) -> str:
        return "vina_dock"

    @property
    def summary_template(self) -> str:
        return "Docking ligand to receptor with Autodock Vina..."

    def format_summary(self, arguments: dict) -> str:
        """Custom summary with bounding box info."""
        center_x = arguments.get("center_x", "?")
        center_y = arguments.get("center_y", "?")
        center_z = arguments.get("center_z", "?")
        return f"Docking at ({center_x}, {center_y}, {center_z}) with Autodock Vina..."

    @property
    def service_url(self) -> str:
        """URL of the Vina service container."""
        return os.environ.get("VINA_SERVICE_URL", "http://vina:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        """This tool retrieves refs and stores results."""
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        """Docking can take a while; we still wait for it, but opt into
        JobManager tracking (when a JobManager is present -- see ADR 0001 and
        ToolRegistry._execute_impl) so this call's status is recorded as a
        real Job row instead of only appearing as an OTel span. This is the
        P0 reference implementation for durable job semantics; behavior is
        unchanged for callers that don't pass a JobManager, which today is
        every path except the production chat endpoint."""
        return True

    def get_schema(self) -> dict[str, Any]:
        """Get OpenAI-compatible function schema."""
        return {
            "type": "function",
            "function": {
                "name": "vina_dock",
                "description": (
                    "Dock a small-molecule ligand to a protein receptor (AutoDock Vina / "
                    "Vinardo / AD4, GPU Uni-Dock or hydrated AD4). Returns binding affinity "
                    "in kcal/mol (more negative = stronger: > -6 weak, -6 to -9 moderate, "
                    "< -9 strong) and docked pose reference."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "receptor_pdb_ref": {
                            "type": "string",
                            "description": "Receptor PDB reference (e.g. 'pdb_abc123').",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "ligand_sdf_ref": {
                            "type": "string",
                            "description": "Ligand SDF reference (e.g. 'sdf_xyz789').",
                            "x-aevom-reference": {"data_type": "sdf"},
                        },
                        "center_x": {"type": "number", "description": "Box center X (A)."},
                        "center_y": {"type": "number", "description": "Box center Y (A)."},
                        "center_z": {"type": "number", "description": "Box center Z (A)."},
                        "size_x": {"type": "number", "description": "Box size X (A, default 20)."},
                        "size_y": {"type": "number", "description": "Box size Y (A, default 20)."},
                        "size_z": {"type": "number", "description": "Box size Z (A, default 20)."},
                        "exhaustiveness": {
                            "type": "integer",
                            "description": "Search effort 1-64 (default 16; 32-64 for production).",
                        },
                        "remove_water": {
                            "type": "boolean",
                            "description": "Strip receptor waters (default true; pass false only for curated structural waters).",
                        },
                        "remove_heteroatoms": {
                            "type": "boolean",
                            "description": "Strip cofactors/ions (default true; false to retain metals/heme).",
                        },
                        "scoring": {
                            "type": "string",
                            "enum": ["vina", "vinardo", "ad4"],
                            "default": "vina",
                            "description": "Scoring function ('vina', 'vinardo', or 'ad4'; implied 'ad4' when hydrate=true).",
                        },
                        "hydrate": {
                            "type": "boolean",
                            "default": False,
                            "description": "AD4 hydrated docking with displaceable W pseudo-atoms (implies scoring='ad4').",
                        },
                        "flex_residues": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": 8,
                            "description": "Flexible side chains (e.g. ['A:242']; keep to 1-4 pocket residues).",
                        },
                        "ph": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 14.0,
                            "default": 7.4,
                            "description": "pH for ligand protonation prep.",
                        },
                        "ionize": {
                            "type": "boolean",
                            "default": True,
                            "description": "Apply dimorphite_dl pH protonation prep (default true).",
                        },
                        "enumerate_states": {
                            "type": "boolean",
                            "default": False,
                            "description": "Dock multiple microstates within pH +/- 0.5.",
                        },
                        "max_states": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 16,
                            "default": 4,
                            "description": "Max microstates when enumerate_states=true.",
                        },
                        "seed": {
                            "type": "integer",
                            "minimum": 0,
                            "default": 42,
                            "description": "Random seed (default 42; 0 = random).",
                        },
                        "search_mode": {
                            "type": "string",
                            "enum": ["fast", "balance", "detail"],
                            "description": "Uni-Dock GPU thoroughness preset.",
                        },
                        "pose_constraints": {
                            "type": "array",
                            "maxItems": 8,
                            "description": "Post-docking contact constraints to promote/annotate poses matching pharmacophore residues.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "residue_number": {"type": "integer", "description": "Receptor residue number."},
                                    "atom_names": {"type": "array", "items": {"type": "string"}, "description": "Receptor atom names (e.g. ['ND2','OD1'])."},
                                    "chain": {"type": "string", "description": "Chain ID."},
                                    "residue_name": {"type": "string", "description": "Expected residue name (e.g. 'ASN')."},
                                    "max_distance": {"type": "number", "minimum": 0.1, "maximum": 15.0, "default": 3.5, "description": "Max contact distance (A)."},
                                    "ligand_elements": {"type": "array", "items": {"type": "string"}, "description": "Allowed ligand heavy elements (default N, O)."},
                                    "label": {"type": "string", "description": "Constraint label."},
                                },
                                "required": ["residue_number"],
                            },
                        },
                        "constraint_mode": {
                            "type": "string",
                            "enum": ["report", "rank"],
                            "default": "rank",
                            "description": "'rank' promotes satisfying poses; 'report' annotates only.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Short label for the stored complex.",
                        },
                    },
                    "required": [
                        "receptor_pdb_ref",
                        "ligand_sdf_ref",
                        "center_x",
                        "center_y",
                        "center_z",
                    ],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute Vina docking via the auto-routing pipeline.

        Sends receptor content (PDB or pre-prepared PDBQT) and ligand
        SDF to the ``/dock-auto`` endpoint which auto-detects the
        receptor format, skips preparation for PDBQT, and selects the
        optimal docking strategy (flexible vs rigid ensemble).
        """
        receptor_pdb_ref = arguments.get("receptor_pdb_ref", "")
        ligand_sdf_ref = arguments.get("ligand_sdf_ref", "")
        center_x = arguments.get("center_x")
        center_y = arguments.get("center_y")
        center_z = arguments.get("center_z")
        size_x = arguments.get("size_x", 20.0)
        size_y = arguments.get("size_y", 20.0)
        size_z = arguments.get("size_z", 20.0)
        exhaustiveness = arguments.get("exhaustiveness", 16)
        # Defaulted here rather than left to the service so the value the tool
        # used is the value recorded in the artifact's provenance below.
        remove_water = arguments.get("remove_water", True)
        remove_heteroatoms = arguments.get("remove_heteroatoms", True)
        scoring = arguments.get("scoring", "vina")
        hydrate = bool(arguments.get("hydrate", False))
        flex_residues = arguments.get("flex_residues") or []
        ph = float(arguments.get("ph", 7.4))
        ionize = bool(arguments.get("ionize", True))
        enumerate_states = bool(arguments.get("enumerate_states", False))
        max_states = int(arguments.get("max_states", 4))
        seed = int(arguments.get("seed", 42))
        search_mode = arguments.get("search_mode")
        pose_constraints = arguments.get("pose_constraints") or []
        constraint_mode = arguments.get("constraint_mode", "rank")
        description = arguments.get("description")

        if scoring not in ("vina", "vinardo", "ad4"):
            return ToolResult.invalid_arguments(
                f"scoring must be 'vina', 'vinardo', or 'ad4', not '{scoring}'."
            )
        if search_mode is not None and search_mode not in ("fast", "balance", "detail"):
            return ToolResult.invalid_arguments(
                f"search_mode must be 'fast', 'balance', or 'detail', not '{search_mode}'."
            )
        if flex_residues and not (
            isinstance(flex_residues, list) and all(isinstance(r, str) and r.strip() for r in flex_residues)
        ):
            return ToolResult.invalid_arguments(
                "flex_residues must be a list of residue strings such as ['A:242'] or ['A/TYR242']."
            )

        if pose_constraints:
            if not isinstance(pose_constraints, list) or not all(
                isinstance(c, dict) and c.get("residue_number") is not None
                for c in pose_constraints
            ):
                return ToolResult.invalid_arguments(
                    "pose_constraints must be a list of objects each naming a "
                    "'residue_number'."
                )
            if constraint_mode not in ("report", "rank"):
                return ToolResult.invalid_arguments(
                    f"constraint_mode must be 'report' or 'rank', not '{constraint_mode}'."
                )

        if not receptor_pdb_ref:
            return ToolResult.error("receptor_pdb_ref is required")
        if not ligand_sdf_ref:
            return ToolResult.error("ligand_sdf_ref is required")
        if center_x is None or center_y is None or center_z is None:
            return ToolResult.error(
                "center_x, center_y, and center_z are required. "
                "These define the center of the docking search box."
            )

        if self._storage is None:
            return ToolResult.error(
                "Storage service not available. Cannot retrieve molecular data."
            )

        try:
            # 1. Retrieve receptor PDB from storage
            logger.info(f"Retrieving receptor from {receptor_pdb_ref}")
            try:
                receptor_pdb = await self._storage.retrieve(receptor_pdb_ref)
                receptor_pdb_content = receptor_pdb.decode("utf-8")
            except InvalidReferenceError:
                return ToolResult.error(
                    f"Invalid receptor reference: '{receptor_pdb_ref}'. "
                    "Use fetch_and_clean_pdb to download a PDB first, which returns "
                    "a reference like 'pdb_abc12345'."
                )
            except ArtifactNotFoundError:
                return ToolResult.error(
                    f"Receptor not found: '{receptor_pdb_ref}'. "
                    "Use openfold3 to predict a protein structure first."
                )

            # 2. Retrieve ligand SDF from storage
            logger.info(f"Retrieving ligand from {ligand_sdf_ref}")

            if not ligand_sdf_ref.startswith("sdf_") or len(ligand_sdf_ref) < 12:
                if ligand_sdf_ref.isdigit():
                    return ToolResult.error(
                        f"Invalid ligand reference: '{ligand_sdf_ref}' appears to be a PubChem CID, not an SDF reference. "
                        f"Use aevom.download_pubchem_sdf({ligand_sdf_ref}) to download and store the SDF, "
                        "which returns a proper reference like 'sdf_abc12345'."
                    )
                return ToolResult.error(
                    f"Invalid ligand reference format: '{ligand_sdf_ref}'. "
                    "Expected format: 'sdf_xxxxxxxx' (e.g., 'sdf_abc12345'). "
                    "Use aevom.download_pubchem_sdf() or generate_3d_coordinates to get a valid SDF reference."
                )

            try:
                ligand_sdf = await retrieve_molecule(self._storage, ligand_sdf_ref)
                ligand_sdf_content = ligand_sdf.decode("utf-8")
            except MultiRecordError as exc:
                return ToolResult.error(str(exc))
            except InvalidReferenceError:
                return ToolResult.error(
                    f"Invalid ligand reference: '{ligand_sdf_ref}'. "
                    "Use download_pubchem_sdf or generate_3d_coordinates to create an SDF, "
                    "which returns a reference like 'sdf_abc12345'."
                )
            except ArtifactNotFoundError:
                return ToolResult.error(
                    f"Ligand not found: '{ligand_sdf_ref}'. "
                    "The reference looks valid but the data doesn't exist in storage. "
                    "Use aevom.download_pubchem_sdf() or generate_3d_coordinates to create a new SDF reference."
                )

            # 3. Call /dock-auto — single request handles preparation,
            #    strategy selection, conformer generation, and docking.
            num_conformers = int(os.environ.get("CONFORMER_COUNT", "50"))
            rot_bond_threshold = int(os.environ.get("ROT_BOND_THRESHOLD", "15"))

            logger.info(
                f"Calling /dock-auto: center=({center_x}, {center_y}, {center_z}), "
                f"exhaustiveness={exhaustiveness}"
            )
            try:
                request_body = {
                    "receptor_pdb": receptor_pdb_content,
                    "ligand_sdf": ligand_sdf_content,
                    "center_x": float(center_x),
                    "center_y": float(center_y),
                    "center_z": float(center_z),
                    "size_x": float(size_x),
                    "size_y": float(size_y),
                    "size_z": float(size_z),
                    "exhaustiveness": int(exhaustiveness),
                    "num_modes": 9,
                    "num_conformers": num_conformers,
                    "rot_bond_threshold": rot_bond_threshold,
                    "remove_water": bool(remove_water),
                    "remove_heteroatoms": bool(remove_heteroatoms),
                    "ph": ph,
                    "ionize": ionize,
                    "enumerate_states": enumerate_states,
                    "max_states": max_states,
                    "seed": seed,
                    "scoring": "ad4" if hydrate else scoring,
                    "hydrate": hydrate,
                }
                if flex_residues:
                    request_body["flex_residues"] = flex_residues
                if search_mode:
                    request_body["search_mode"] = search_mode
                if pose_constraints:
                    request_body["pose_constraints"] = pose_constraints
                    request_body["constraint_mode"] = constraint_mode
                dock_response = await self._call_service(
                    endpoint="/dock-auto",
                    method="POST",
                    json_data=request_body,
                    timeout=600.0,
                )

                if not dock_response.get("success"):
                    error = dock_response.get("error", "Unknown docking error")
                    return ToolResult.error(f"Docking failed: {error}")

            except Exception as e:
                logger.error(f"Docking failed: {e}")
                return ToolResult.error(f"Docking execution failed: {str(e)}")

            # 4. Extract results
            poses = dock_response.get("poses", [])
            if not poses:
                return ToolResult.error("Docking completed but no poses were found")

            best_affinity = dock_response.get("best_affinity")
            gpu_used = dock_response.get("gpu_accelerated", False)
            engine = dock_response.get("engine", "vina")
            scoring_used = dock_response.get("scoring_function", "ad4" if hydrate else scoring)
            seed_used = dock_response.get("seed", seed if seed > 0 else None)
            search_mode_used = dock_response.get("search_mode")
            effective_exhaustiveness = dock_response.get("effective_exhaustiveness")
            hydrated_used = bool(dock_response.get("hydrated", hydrate))
            flex_used = dock_response.get("flex_residues") or list(flex_residues)
            docked_smiles = dock_response.get("docked_smiles") or poses[0].get("docked_smiles")
            formal_charge = dock_response.get("formal_charge")
            if formal_charge is None:
                formal_charge = poses[0].get("formal_charge")
            exec_time = dock_response.get("execution_time_ms", 0)
            docking_mode = dock_response.get("docking_mode", "flexible")
            conformers_generated = dock_response.get("conformers_generated", 0)
            rotatable_bonds = dock_response.get("rotatable_bonds")

            best_pose_pdbqt = poses[0].get("pdbqt", "")
            best_pose_flex_pdbqt = poses[0].get("flex_pdbqt")
            best_pose_waters = poses[0].get("retained_waters") or []
            best_pose_displaced_waters = int(poses[0].get("displaced_waters_count") or 0)
            if not best_pose_pdbqt:
                return ToolResult.error("Best pose has no coordinate data")

            # 5. Parse best pose PDBQT into a Biopython Residue, then
            #    combine with the receptor into a single complex PDB.
            ligand_residue = self._parse_pdbqt_ligand(best_pose_pdbqt)

            logger.info(
                "Combining receptor and docked ligand into complex using Biopython..."
            )
            complex_pdb = self._combine_receptor_ligand_pdb(
                receptor_pdb=receptor_pdb_content,
                ligand_residue=ligand_residue,
                ligand_chain_id="Z",
                flex_pdbqt=best_pose_flex_pdbqt,
                retained_waters=best_pose_waters,
            )
            # Z unless the receptor already had a chain Z.
            ligand_chain = _ligand_chain(complex_pdb, ligand_residue.resname) or "Z"

            # 6. Store the pose as a whole molecule (for MD), plus a multi-pose SDF
            # when >1 pose is returned so downstream tools (e.g. gnina_rescore,
            # pose_validate) can inspect or rescore every mode rather than only Pose 1.
            pose_sdf_ref = None
            all_poses_sdf_ref = None
            best_pose_sdf = poses[0].get("sdf")
            if best_pose_sdf:
                pose_sdf_ref = await self._storage.store(
                    data_type="sdf",
                    content=best_pose_sdf.encode("utf-8"),
                    metadata={
                        "source": "vina_dock",
                        "role": "docked_pose",
                        "affinity_kcal_mol": best_affinity,
                        "engine": engine,
                        "receptor_ref": receptor_pdb_ref,
                        "ligand_ref": ligand_sdf_ref,
                        "provenance": ArtifactProvenance(
                            source_tool=self.name, input_refs=[receptor_pdb_ref, ligand_sdf_ref],
                        ).to_dict(),
                    },
                    description=f"{description or 'Docked ligand'}: best pose, all hydrogens and bond orders",
                )
            pose_sdf_blocks: list[str] = []
            for rank_idx, p_entry in enumerate(poses, start=1):
                p_sdf = p_entry.get("sdf")
                if not p_sdf:
                    continue
                p_aff = p_entry.get("affinity")
                # Preserve leading blank CTAB title line (RDKit MolBlocks start with '\n     RDKit ...');
                # calling .strip() shifts the 3-line SDF header and makes OpenBabel/GNINA drop every pose.
                block = p_sdf.rstrip("\r\n")
                extra_tags = f"> <pose_rank>\n{rank_idx}\n"
                if p_aff is not None:
                    extra_tags += f"\n> <affinity_kcal_mol>\n{float(p_aff):.4f}\n"
                if block.endswith("$$$$"):
                    block = block[:-4].rstrip("\r\n") + "\n" + extra_tags + "\n$$$$"
                else:
                    block = block + "\n" + extra_tags + "\n$$$$"
                pose_sdf_blocks.append(block)
            if len(pose_sdf_blocks) > 1:
                all_poses_sdf_text = "\n".join(pose_sdf_blocks) + "\n"
                all_poses_sdf_ref = await self._storage.store(
                    data_type="sdf",
                    content=all_poses_sdf_text.encode("utf-8"),
                    metadata={
                        "source": "vina_dock",
                        "role": "docked_poses_all",
                        "num_poses": len(pose_sdf_blocks),
                        "best_affinity_kcal_mol": best_affinity,
                        "engine": engine,
                        "receptor_ref": receptor_pdb_ref,
                        "ligand_ref": ligand_sdf_ref,
                        "provenance": ArtifactProvenance(
                            source_tool=self.name, input_refs=[receptor_pdb_ref, ligand_sdf_ref],
                        ).to_dict(),
                    },
                    description=f"{description or 'Docked ligand'}: all {len(pose_sdf_blocks)} poses",
                )
            pose_metadata = {
                "source": "vina_dock",
                "affinity_kcal_mol": best_affinity,
                "num_poses": len(poses),
                "gpu_accelerated": gpu_used,
                # Recorded per pose because two scores are only comparable if
                # the same engine produced them, and that is not recoverable
                # from the number afterwards.
                "engine": engine,
                "scoring_function": scoring_used,
                "seed": seed_used,
                "search_mode": search_mode_used,
                "effective_exhaustiveness": effective_exhaustiveness,
                "hydrated": hydrated_used,
                "flex_residues": flex_used,
                "docked_smiles": docked_smiles,
                "formal_charge": formal_charge,
                "retained_waters": best_pose_waters,
                "displaced_waters_count": best_pose_displaced_waters,
                "execution_time_ms": exec_time,
                "receptor_ref": receptor_pdb_ref,
                "ligand_ref": ligand_sdf_ref,
                "ligand_chain": ligand_chain,
                "pose_sdf_ref": pose_sdf_ref,
                "all_poses_sdf_ref": all_poses_sdf_ref,
                "center": [center_x, center_y, center_z],
                "size": [size_x, size_y, size_z],
                "exhaustiveness": exhaustiveness,
                "remove_water": bool(remove_water),
                "remove_heteroatoms": bool(remove_heteroatoms),
                "is_complex": True,
                "docking_mode": docking_mode,
                "conformers_generated": conformers_generated,
                "rotatable_bonds": rotatable_bonds,
                # Whether the returned pose actually makes the contacts that were
                # asked for, and how far each one came out. Without this a
                # constrained run is indistinguishable from an unconstrained one
                # after the fact, so a pose chosen in spite of the constraints
                # would read as a pose chosen because of them.
                **(
                    {
                        "constraint_mode": constraint_mode,
                        "satisfies_constraints": poses[0].get("satisfies_constraints"),
                        "constraint_distances": poses[0].get("constraint_distances"),
                    }
                    if pose_constraints
                    else {}
                ),
                # Scientific artifact envelope (ADR 0001): units and lineage,
                # lifted into dedicated DataArtifact columns by the storage
                # repository. Additive -- metadata_json keeps every field
                # above unchanged for existing readers.
                "units": {"affinity": "kcal/mol"},
                "provenance": ArtifactProvenance(
                    source_tool=self.name,
                    input_refs=[receptor_pdb_ref, ligand_sdf_ref],
                    parameters={
                        "center": [center_x, center_y, center_z],
                        "size": [size_x, size_y, size_z],
                        "exhaustiveness": exhaustiveness,
                        "remove_water": bool(remove_water),
                        "remove_heteroatoms": bool(remove_heteroatoms),
                        "scoring": scoring_used,
                        "hydrate": hydrated_used,
                        "flex_residues": flex_used,
                        "seed": seed_used,
                        "ph": ph,
                    },
                ).to_dict(),
            }

            # 6b. Run PoseBusters geometry & steric validation on the best pose
            # (annotates and warns prominently on clashes; never discards the pose).
            pose_validation_note = ""
            if best_pose_sdf:
                from .pose_validation import (
                    format_pose_validation_note,
                    validate_docked_poses,
                )

                val = await validate_docked_poses(
                    receptor_pdb_content,
                    [
                        {
                            "name": ligand_residue.resname or "ligand",
                            "sdf": best_pose_sdf,
                            "template_smiles": docked_smiles,
                        }
                    ],
                )
                if val and val.get("results"):
                    pose_metadata["pose_validation"] = val["results"][0]
                    pose_validation_note = format_pose_validation_note(val, batch=False)

            pose_ref = await self._storage.store(
                data_type="pdb",
                content=complex_pdb.encode("utf-8"),
                metadata=pose_metadata,
                description=description,
            )

            logger.info(
                f"Docking complete: affinity={best_affinity:.2f} kcal/mol, "
                f"mode={docking_mode}, stored complex as {pose_ref}"
            )

            # 7. Build result message
            message = format_storage_message(
                data_type="pdb",
                reference=pose_ref,
                source_description="receptor-ligand docked complex",
                accepting_tools=["visualize_pdb"],
            )

            lig_resname = ligand_residue.resname
            message += (
                f"\n\nDocking Results:\n"
                f"- Best binding affinity: {best_affinity:.2f} kcal/mol\n"
                f"- Number of poses found: {len(poses)}\n"
                f"- Execution time: {exec_time}ms\n"
                f"- Complex structure: Receptor + Ligand (chain {ligand_chain})\n"
                f"- Ligand residue name in complex: {lig_resname} (chain {ligand_chain}, residue 1)\n"
                f"- Docking mode: {docking_mode}\n"
            )
            if pose_sdf_ref:
                message += (
                    f"- Docked pose as a whole molecule (all hydrogens, bond orders): {pose_sdf_ref}. For MD, "
                    f"use md_equilibrate(structure_ref='{receptor_pdb_ref}', ligand_refs=['{pose_sdf_ref}']); "
                    "the complex PDB is for viewing only.\n"
                )
            if all_poses_sdf_ref:
                message += (
                    f"- All {len(pose_sdf_blocks)} docked poses (multi-record SDF for gnina_rescore / "
                    f"pose_validate): {all_poses_sdf_ref}\n"
                )

            if docking_mode == "rigid_ensemble":
                message += f"- Conformers generated: {conformers_generated}\n"
            if rotatable_bonds is not None:
                message += f"- Rotatable bonds: {rotatable_bonds}\n"
            # Stated either way. Silence here is how a campaign runs entirely
            # on CPU Vina without anyone noticing that the GPU image was never
            # brought up.
            if engine == "unidock":
                message += (
                    f"- Engine: Uni-Dock (GPU, scoring={scoring_used}"
                    + (f", search_mode={search_mode_used}" if search_mode_used else "")
                    + ")\n"
                    if gpu_used
                    else f"- Engine: Uni-Dock (CPU, scoring={scoring_used})\n"
                )
            else:
                message += f"- Engine: AutoDock Vina (CPU, scoring={scoring_used})\n"
            if hydrated_used:
                water_counts = f"{len(best_pose_waters)} water site(s) retained"
                if best_pose_displaced_waters > 0:
                    water_counts += f", {best_pose_displaced_waters} displaced"
                message += f"- Hydrated docking (AD4 W.map): enabled ({water_counts})\n"
                for idx, w in enumerate(best_pose_waters[:5], start=1):
                    w_e = w.get("w_energy_kcal_mol")
                    strength = w.get("strength")
                    e_part = f", W.map={w_e:.2f} kcal/mol ({strength})" if w_e is not None else ""
                    message += (
                        f"  - Retained water W{idx} (chain W, HOH {idx}): "
                        f"({w['x']:.2f}, {w['y']:.2f}, {w['z']:.2f}){e_part}\n"
                    )
            if flex_used:
                message += f"- Flexible side chains: {', '.join(flex_used)}\n"
            if docked_smiles:
                charge_str = f" (charge {formal_charge:+d})" if formal_charge is not None else ""
                message += f"- Docked protonation/tautomer state: `{docked_smiles}`{charge_str}\n"
            if seed_used is not None:
                message += f"- Random seed: {seed_used}\n"
            if pose_validation_note:
                message += pose_validation_note

            if pose_constraints:
                satisfied = poses[0].get("satisfies_constraints")
                distances = poses[0].get("constraint_distances") or {}
                shown = ", ".join(
                    f"{name} {value:.2f} A" if isinstance(value, (int, float))
                    else f"{name} not made"
                    for name, value in list(distances.items())[:6]
                )
                if satisfied:
                    message += (
                        f"- Pose constraints: satisfied by the returned pose"
                        + (f" ({shown})\n" if shown else "\n")
                    )
                else:
                    # Said plainly, because a run where nothing qualified still
                    # returns a pose and that pose is the plain best-scoring one.
                    ranked = sum(1 for p in poses if p.get("satisfies_constraints"))
                    message += (
                        f"- Pose constraints: NOT satisfied by the returned pose"
                        + (f" ({shown})" if shown else "")
                        + f"; {ranked} of {len(poses)} poses made the contacts. "
                        "The pose above is the best-scoring one, not a constrained "
                        "one -- treat it as unconstrained.\n"
                    )

            if best_affinity > -6:
                message += "\nInterpretation: Weak binding (> -6 kcal/mol)"
            elif best_affinity > -9:
                message += "\nInterpretation: Moderate binding (-6 to -9 kcal/mol, typical drug range)"
            else:
                message += "\nInterpretation: Strong binding (< -9 kcal/mol)"

            return ToolResult.data_reference(
                reference=pose_ref,
                data_type="pdb",
                message=message,
                metadata=pose_metadata,
            )

        except Exception as e:
            logger.exception("Vina docking failed")
            return ToolResult.error(f"Docking failed: {str(e)}")

    def _parse_pdbqt_ligand(self, pdbqt_content: str, resname: str = "UNL"):
        """Parse PDBQT and build a Biopython Residue with all ligand atoms.

        Handles Vina-specific atom types (A, OA, HD, NA, etc.) and generates
        unique atom names. Returns a single HETATM Residue (resseq=1) that
        can be passed directly to ``_combine_receptor_ligand_pdb``.

        This replaces the old ``_pdbqt_to_pdb`` approach which used brittle
        manual PDB column formatting, causing per-atom residue numbering that
        broke Molstar entity classification.

        Args:
            pdbqt_content: PDBQT format string from Vina.
            resname: Residue name for the ligand (default ``UNL``).

        Returns:
            A ``Bio.PDB.Residue.Residue`` containing all ligand atoms.
        """
        import numpy
        from Bio.PDB.Atom import Atom
        from Bio.PDB.Residue import Residue

        residue = Residue(("H_" + resname, 1, " "), resname, " ")
        element_counts: dict[str, int] = {}
        skip_keywords = {"ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"}
        serial = 0

        in_flex = False
        for line in pdbqt_content.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if not parts:
                continue

            keyword = parts[0]
            if keyword == "BEGIN_RES":
                in_flex = True
                continue
            if keyword == "END_RES":
                in_flex = False
                continue
            if in_flex or keyword in skip_keywords:
                continue

            if keyword in ("ATOM", "HETATM"):
                vina_type = ""
                if len(line) > 77:
                    vina_type = line[77:].split()[0] if line[77:].strip() else ""
                # Hydrated docking spherical water pseudo-atoms ('W') belong in
                # water HOH records, never as tungsten ('W') atoms on the ligand.
                if vina_type.strip().upper() == "W":
                    continue

                element = self._vina_type_to_element(vina_type)

                element_counts[element] = element_counts.get(element, 0) + 1
                count = element_counts[element]

                if len(element) == 1:
                    atom_name = f" {element}{count:<2d}"
                else:
                    atom_name = f"{element}{count:<2d}"
                atom_name = atom_name[:4]

                try:
                    x = float(line[30:38].strip())
                    y = float(line[38:46].strip())
                    z = float(line[46:54].strip())
                except (ValueError, IndexError):
                    continue

                serial += 1
                atom = Atom(
                    name=atom_name.strip(),
                    coord=numpy.array([x, y, z], dtype="f"),
                    bfactor=0.0,
                    occupancy=1.0,
                    altloc=" ",
                    fullname=atom_name,
                    serial_number=serial,
                    element=element,
                )
                residue.add(atom)

        return residue

    def _vina_type_to_element(self, vina_type: str) -> str:
        """Convert Vina atom type to element symbol.

        Vina/AutoDock atom types include:
        - A: Aromatic carbon
        - C: Aliphatic carbon
        - NA: Nitrogen H-bond acceptor
        - N: Nitrogen (other)
        - OA: Oxygen H-bond acceptor
        - O: Oxygen (other)
        - SA: Sulfur H-bond acceptor
        - S: Sulfur (other)
        - HD: Hydrogen H-bond donor (polar H)
        - H: Hydrogen (other)
        - F, Cl, Br, I: Halogens
        - P: Phosphorus
        - Fe, Zn, Mg, Ca, Mn: Metals

        Args:
            vina_type: Vina atom type string.

        Returns:
            Element symbol (1-2 characters).
        """
        vina_type = vina_type.strip().upper()

        # Map Vina types to elements
        type_map = {
            "A": "C",  # Aromatic carbon
            "C": "C",  # Carbon
            "NA": "N",  # Nitrogen acceptor
            "N": "N",  # Nitrogen
            "OA": "O",  # Oxygen acceptor
            "O": "O",  # Oxygen
            "SA": "S",  # Sulfur acceptor
            "S": "S",  # Sulfur
            "HD": "H",  # Hydrogen donor
            "H": "H",  # Hydrogen
            "F": "F",  # Fluorine
            "CL": "CL",  # Chlorine
            "BR": "BR",  # Bromine
            "I": "I",  # Iodine
            "P": "P",  # Phosphorus
            "FE": "FE",  # Iron
            "ZN": "ZN",  # Zinc
            "MG": "MG",  # Magnesium
            "CA": "CA",  # Calcium (element, not alpha carbon)
            "MN": "MN",  # Manganese
        }

        if vina_type in type_map:
            return type_map[vina_type]

        # Fallback: use first 1-2 characters
        if vina_type:
            return (
                vina_type[:2]
                if len(vina_type) >= 2 and vina_type[1].isalpha()
                else vina_type[0]
            )

        return "C"  # Default to carbon

    def _combine_receptor_ligand_pdb(
        self,
        receptor_pdb: str,
        ligand_residue,
        ligand_chain_id: str = "Z",
        *,
        flex_pdbqt: Optional[str] = None,
        retained_waters: Optional[list[dict[str, Any]]] = None,
    ) -> str:
        """Combine receptor and docked ligand into a single complex PDB.

        Accepts a pre-built Biopython ``Residue`` for the ligand (from
        ``_parse_pdbqt_ligand``) and the receptor as a PDB string.
        When ``flex_pdbqt`` is provided, splices the moved side-chain atom
        coordinates back into the matching receptor residues in-place.
        When ``retained_waters`` is provided (from AD4 hydrated docking),
        writes each retained ``W`` pseudo-atom as an ``HOH`` oxygen on an
        unused water chain.
        ``PDBIO.save()`` handles TER records, serial renumbering, and
        column alignment automatically.
        """
        import numpy
        from Bio.PDB import PDBParser, PDBIO
        from Bio.PDB.Atom import Atom
        from Bio.PDB.Chain import Chain
        from Bio.PDB.Residue import Residue

        parser = PDBParser(QUIET=True)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as f:
            f.write(receptor_pdb)
            receptor_path = f.name

        try:
            receptor_struct = parser.get_structure("receptor", receptor_path)
        finally:
            os.unlink(receptor_path)

        receptor_model = receptor_struct[0]

        # Splice moved flexible side-chain coordinates back onto their receptor residues.
        if flex_pdbqt and flex_pdbqt.strip():
            moved_coords: dict[tuple[str, int, str], numpy.ndarray] = {}
            for line in flex_pdbqt.splitlines():
                if not line.startswith(("ATOM", "HETATM")) or len(line) < 54:
                    continue
                try:
                    chain_id = line[21:22].strip()
                    resnum = int(line[22:26].strip())
                    atom_name = line[12:16].strip().upper()
                    coord = numpy.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                        dtype="f",
                    )
                    moved_coords[(chain_id, resnum, atom_name)] = coord
                except (ValueError, IndexError):
                    continue
            if moved_coords:
                for chain in receptor_model:
                    for residue in chain:
                        resnum = residue.id[1]
                        for atom in residue:
                            key = (chain.id.strip(), resnum, atom.get_name().strip().upper())
                            if key in moved_coords:
                                atom.set_coord(moved_coords[key])

        receptor_chain_ids = {chain.id for chain in receptor_model}
        if ligand_chain_id in receptor_chain_ids:
            for candidate in "ZYXWVUTSRQPONMLKJIHGFEDCB":
                if candidate not in receptor_chain_ids:
                    ligand_chain_id = candidate
                    break

        new_chain = Chain(ligand_chain_id)

        new_residue = Residue(
            ligand_residue.id, ligand_residue.resname, ligand_residue.segid
        )
        for atom in ligand_residue:
            new_residue.add(atom.copy())
        new_chain.add(new_residue)

        receptor_model.add(new_chain)

        if retained_waters:
            used_chains = {chain.id for chain in receptor_model}
            water_chain_id = "W"
            if water_chain_id in used_chains:
                for candidate in "WVUTSRQPONMLKJIHGFEDCB":
                    if candidate not in used_chains:
                        water_chain_id = candidate
                        break
            water_chain = Chain(water_chain_id)
            for idx, water in enumerate(retained_waters, start=1):
                try:
                    wx, wy, wz = float(water["x"]), float(water["y"]), float(water["z"])
                except (KeyError, TypeError, ValueError):
                    continue
                w_res = Residue(("W", idx, " "), "HOH", " ")
                w_atom = Atom(
                    name="O",
                    coord=numpy.array([wx, wy, wz], dtype="f"),
                    bfactor=0.0,
                    occupancy=1.0,
                    altloc=" ",
                    fullname=" O  ",
                    serial_number=idx,
                    element="O",
                )
                w_res.add(w_atom)
                water_chain.add(w_res)
            if len(water_chain):
                receptor_model.add(water_chain)

        pdb_io = PDBIO()
        pdb_io.set_structure(receptor_struct)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=False) as f:
            output_path = f.name

        try:
            pdb_io.save(output_path)
            with open(output_path, "r") as f:
                combined_pdb = f.read()
        finally:
            os.unlink(output_path)

        return combined_pdb


def _ligand_chain(complex_pdb: str, resname: str) -> Optional[str]:
    """The chain the docked ligand residue ended up on."""
    for line in complex_pdb.splitlines():
        if line.startswith("HETATM") and line[17:20].strip() == resname:
            return line[21].strip() or None
    return None
