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

"""Turn a ligand residue of a structure into an MD-ready molecule.

A ligand in a PDB file has coordinates but no bond orders, and often no
hydrogens. An agent once filled that gap itself: it read a hydrogen-complete
residue with ``MolFromPDBBlock(sanitize=True)``, got a fully saturated SMILES
(aromatic rings as cyclohexanes, a nitrile as CH2-NH2), and passed it to
``md_equilibrate``. The run failed with "radical electrons", and the next half
hour went to explaining chemistry that was not there.

This tool takes the chemistry from RDKit -- the residue's own hydrogens through
rdDetermineBonds, or a template the user supplies -- checks it against the file,
and stores the result as an SDF (crystal pose, every hydrogen) for
``md_equilibrate(ligand_refs=...)``. When the file cannot say something (bond
orders without hydrogens, the net charge, which copy), it refuses and says what to
ask the user for.

The chemistry lives in ``services/rdkit/app/crystal_ligand.py``.
"""

import logging
import os
from typing import Any, Optional

from api.storage import (
    ArtifactNotFoundError,
    InvalidReferenceError,
    MultiRecordError,
    retrieve_molecule,
)

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

# Perception is milliseconds; comparing altlocs and scanning charges on a refusal
# is a few seconds for a large ligand.
REQUEST_TIMEOUT = 120.0

# Mismatching atoms listed before the rest are counted.
MAX_LISTED_MISMATCHES = 6

NEXT_STEP = {
    "needs_template": (
        "Ask the user for the compound's SDF (an upload) or SMILES, or its registry ID or CCD code, store it, and "
        "call again with template_ref. Do not derive one from the PDB -- Chem.MolFromPDBBlock(sanitize=True) "
        "saturates every ring -- and do not write one out yourself."
    ),
    "charge_needed": (
        "Ask the user for the compound's net charge and call again with expected_charge. Do not pick one of the "
        "charges RDKit could build; most are artefacts."
    ),
    "charge_mismatch": (
        "The structure's hydrogens describe a different protonation state from the charge given. Tell the user; "
        "which one to simulate is their call."
    ),
    "template_mismatch": (
        "The template is a different molecule or protonation state from the one in the structure. Ask the user "
        "where each came from; do not edit the template until it passes."
    ),
    "hydrogens_incomplete": (
        "The structure lacks hydrogens (docking output keeps only polar ones). For a docked pose, use the docking "
        "run's pose_sdf_ref in md_equilibrate(ligand_refs=...); otherwise ask the user for the compound's SDF or "
        "SMILES and pass it as template_ref."
    ),
    "ambiguous_residue": "Pick one copy with chain and resnum.",
    "not_found": "Check the residue name against the heterogens listed.",
    "bad_template": "The template reference does not hold a readable SDF or SMILES.",
}


class PrepareCrystalLigandTool(ContainerTool):
    """A ligand residue as an MD-ready SDF, with its chemistry from RDKit rather than a guess.

    Data Flow:
        Input: a structure reference, the residue, an optional template reference
        Output: an SDF reference (crystal pose, every hydrogen) and a SMILES reference
    """

    @property
    def name(self) -> str:
        return "prepare_crystal_ligand"

    @property
    def summary_template(self) -> str:
        return "Preparing the crystal ligand for simulation..."

    @property
    def service_url(self) -> str:
        return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.INPUT_RETRIEVES

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "prepare_crystal_ligand",
                "description": (
                    "Turn a ligand residue in a structure into an MD-ready molecule: an SDF with its crystal pose "
                    "and every hydrogen, plus a SMILES reference. Pass the sdf_ref to "
                    "md_equilibrate(ligand_refs=[...]).\n\n"
                    "Use this for any ligand without a real CCD code (LIG, UNL, MOL, an uploaded co-crystal), or "
                    "whenever the ligand's chemistry matters. A PDB file has no bond orders: never derive a SMILES "
                    "from it with Chem.MolFromPDBBlock(sanitize=True), which makes every bond single and fills "
                    "the gaps with invented hydrogens, and never write one out yourself.\n\n"
                    "The chemistry comes from the residue's own hydrogens (RDKit rdDetermineBonds) when the file "
                    "has all of them, or from template_ref -- the compound's SDF or SMILES from the user -- which "
                    "is checked against them. When the file cannot say something it refuses with a status: "
                    "needs_template (no hydrogens), charge_needed (a charged compound: ask for the net charge), "
                    "template_mismatch, hydrogens_incomplete, ambiguous_residue. Relay those to the user; do not "
                    "work around them.\n\n"
                    "The report names alternate conformations and the other heterogens md_equilibrate would "
                    "remove (substrates, cofactors): tell the user before simulating."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_ref": {
                            "type": "string",
                            "description": "The structure holding the ligand, e.g. 'pdb_abc12345' (PDB format).",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "resname": {"type": "string", "description": "The ligand's residue name, e.g. 'LIG'."},
                        "chain": {"type": "string", "description": "Chain, when the residue has several copies."},
                        "resnum": {"type": "integer", "description": "Residue number, with chain."},
                        "altloc": {
                            "type": "string",
                            "description": (
                                "Alternate conformation to use. Default: the one with the highest occupancy."
                            ),
                        },
                        "template_ref": {
                            "type": "string",
                            "description": (
                                "The compound as a stored SDF or SMILES from the user or their registry "
                                "('sdf_...' or 'smiles_...'). Required when the residue has no hydrogens."
                            ),
                            "x-aevom-reference": {"data_type": ["sdf", "smiles"]},
                        },
                        "expected_charge": {
                            "type": "integer",
                            "description": (
                                "The compound's net charge, from the user. Default 0; a charged compound is "
                                "refused (charge_needed) until it is given."
                            ),
                        },
                    },
                    "required": ["structure_ref", "resname"],
                },
            },
        }

    async def _fetch(self, reference: str, kind: str) -> str:
        try:
            content = await retrieve_molecule(self._storage, reference)
        except MultiRecordError as exc:
            raise ValueError(str(exc)) from exc
        except InvalidReferenceError as exc:
            raise ValueError(f"Invalid {kind} reference: '{reference}'.") from exc
        except ArtifactNotFoundError as exc:
            raise ValueError(f"No {kind} found for reference '{reference}'; it may have expired.") from exc
        text = content.decode("utf-8", errors="replace")
        if not text.strip():
            raise ValueError(f"The {kind} stored at '{reference}' is empty.")
        return text

    async def prepare(self, structure_ref: str, resname: str, chain: Optional[str] = None,
                      resnum: Optional[int] = None, altloc: Optional[str] = None,
                      template_ref: Optional[str] = None, expected_charge: Optional[int] = None,
                      session_id: Optional[str] = None) -> dict[str, Any]:
        """Run the service and store the molecule; the service's response with ``sdf_ref`` and ``smiles_ref``.

        Raises:
            ValueError: a reference cannot be read.
            RuntimeError: the RDKit service could not be reached.
        """
        structure = await self._fetch(structure_ref, "structure")
        payload: dict[str, Any] = {"structure_pdb": structure, "resname": resname.strip().upper()}
        if chain:
            payload["chain"] = chain
        if resnum is not None:
            payload["resnum"] = int(resnum)
        if altloc:
            payload["altloc"] = altloc
        if template_ref:
            payload["template"] = await self._fetch(template_ref, "template")
            payload["template_source"] = template_ref
        if expected_charge is not None:
            payload["expected_charge"] = int(expected_charge)
        try:
            response = await self._call_service(endpoint="/crystal-ligand", method="POST", json_data=payload,
                                                timeout=REQUEST_TIMEOUT)
        except Exception as exc:
            logger.exception("Preparing the crystal ligand failed")
            raise RuntimeError(f"Failed to call the RDKit service: {exc}") from exc
        if not response.get("success"):
            return response

        residue = response.get("residue") or {}
        label = (f"{residue.get('resname')} {residue.get('chain') or ''}{residue.get('resnum')}"
                 + (f" altloc {residue['altloc']}" if residue.get("altloc") else ""))
        metadata = {
            "source": "prepare_crystal_ligand",
            "from_structure": structure_ref,
            "residue": residue,
            "chemistry": response.get("source"),
            "template_ref": template_ref,
            "inchikey": response.get("inchikey"),
            "formula": response.get("formula"),
            "formal_charge": response.get("formal_charge"),
            "smiles": response.get("smiles"),
            "name": label,
        }
        if session_id:
            metadata["session_id"] = session_id
        response["sdf_ref"] = await self._storage.store(
            data_type="sdf", content=response["sdf"].encode("utf-8"), metadata=metadata,
            description=f"{label} from {structure_ref}, MD-ready (crystal pose, all hydrogens)")
        response["smiles_ref"] = await self._storage.store(
            data_type="smiles", content=response["smiles"].encode("utf-8"), metadata=metadata,
            description=f"{label} from {structure_ref}")
        return response

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        structure_ref = (arguments.get("structure_ref") or "").strip()
        resname = (arguments.get("resname") or "").strip()
        if not structure_ref or not resname:
            return ToolResult.error("'structure_ref' and 'resname' are required, e.g. "
                                    "{'structure_ref': 'pdb_abc12345', 'resname': 'LIG'}.")
        if len(resname) > 3:
            return ToolResult.error(f"'resname' is at most three characters, got '{resname}'.")
        if self._storage is None:
            return ToolResult.error("Storage service not available. Cannot retrieve structures.")
        expected_charge = arguments.get("expected_charge")
        try:
            response = await self.prepare(
                structure_ref, resname,
                chain=(arguments.get("chain") or "").strip() or None,
                resnum=arguments.get("resnum"),
                altloc=(arguments.get("altloc") or "").strip() or None,
                template_ref=(arguments.get("template_ref") or "").strip() or None,
                expected_charge=int(expected_charge) if expected_charge is not None else None,
            )
        except (ValueError, RuntimeError) as exc:
            return ToolResult.error(str(exc))
        if not response.get("success"):
            return ToolResult.error(self._refusal(response))
        return ToolResult.text(self._summary(response, structure_ref), metadata=self._metadata(response))

    def _refusal(self, response: dict[str, Any]) -> str:
        status = response.get("status") or "error"
        lines = [f"Could not prepare the ligand ({status}): {response.get('error') or 'unknown error'}"]
        mismatches = (response.get("details") or {}).get("mismatches") or []
        if mismatches:
            listed = ", ".join(f"{m['atom']} (structure {m['structure_H']} H, template {m['template_H']} H)"
                               for m in mismatches[:MAX_LISTED_MISMATCHES])
            more = len(mismatches) - MAX_LISTED_MISMATCHES
            lines.append(f"Atoms that disagree: {listed}" + (f", and {more} more." if more > 0 else "."))
        if status in NEXT_STEP:
            lines.append(NEXT_STEP[status])
        return "\n".join(lines)

    def _summary(self, response: dict[str, Any], structure_ref: str) -> str:
        residue = response.get("residue") or {}
        label = (f"{residue.get('resname')} {residue.get('chain') or ''}{residue.get('resnum')}"
                 + (f" (altloc {residue['altloc']})" if residue.get("altloc") else ""))
        stereo = response.get("stereocentres") or {}
        lines = [
            (f"Prepared {label} from {structure_ref}: {response.get('formula')}, net charge "
             f"{response.get('formal_charge'):+d}, {response.get('heavy_atoms')} heavy atoms and every hydrogen, "
             f"in its crystal pose. Chemistry: {response.get('source')}."),
            "Stereocentres: " + (", ".join(f"{atom} {cip}" for atom, cip in stereo.items()) or "none") + ".",
            "",
            f"  {response['sdf_ref']}  MD-ready SDF -> md_equilibrate(structure_ref='{structure_ref}', "
            f"ligand_refs=['{response['sdf_ref']}'])",
            f"  {response['smiles_ref']}  the same molecule as SMILES, for tools that take one",
        ]
        charged = response.get("charged_atoms") or []
        if charged:
            lines.append(f"Formally charged atoms: {', '.join(charged)}.")
        failed = [c["check"] for c in response.get("checks") or [] if c.get("passed") is False]
        if failed:
            lines.append(f"Failed checks: {'; '.join(failed)}. Say so before simulating.")
        others = response.get("other_heterogens") or {}
        if others:
            lines.append("")
            lines.append(
                "Also in the structure: " + ", ".join(f"{name} x{count}" for name, count in others.items())
                + ". md_equilibrate removes these unless they are prepared and passed in ligand_refs too; tell "
                "the user before simulating (a substrate or cofactor may matter)."
            )
        for warning in response.get("warnings") or []:
            lines.append("")
            lines.append(f"Note: {warning}")
        lines.append("")
        lines.append("Show the user the formula, charge and stereocentres before starting MD.")
        return "\n".join(lines)

    def _metadata(self, response: dict[str, Any]) -> dict[str, Any]:
        keys = ("sdf_ref", "smiles_ref", "inchikey", "formula", "formal_charge", "charged_atoms", "heavy_atoms",
                "stereocentres", "source", "residue", "altlocs", "checks", "warnings", "other_heterogens", "atoms")
        return {k: response.get(k) for k in keys}
