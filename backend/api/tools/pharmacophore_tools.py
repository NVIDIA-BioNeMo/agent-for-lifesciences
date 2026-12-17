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

"""Building, comparing and screening against a 3D pharmacophore.

Three tools over :mod:`api.graph.workflows.pharmacophore`:

``pharmacophore_model`` turns a set of docked poses into a model -- typed
feature points with tolerances, the excluded volumes around them, and the
receptor frame they live in.

``pharmacophore_compare`` puts two models side by side and produces a
selectivity model. It refuses to compare models from different crystals unless
it can superpose them first, which is the one thing here that is a safety
property rather than a feature: during development, differencing two PGK models
by residue key returned a confident Jaccard of 0.714 over points 25 A apart.

``pharmacophore_screen`` scores compounds against a model, so a library can be
ranked by what it presents rather than by a difference of two docking scores --
which on this target scored all three CACHE controls the wrong way round.

Each of the three also shows its result in the viewer, through the scene
payload of :mod:`api.graph.workflows.pharmacophore_scene`; a fourth tool,
``visualize_pharmacophore``, shows a stored model again with any docked poses
superposed on it.

The features themselves come from the rdkit service, which sees one ligand at a
time, and their directions come from PLIP, which sees the complex. Neither
service is asked for more than it can answer: notably the per-pose loop here is
deliberate rather than lazy, because PLIP's ``/interactions`` caps a consensus
at 25 structures and a library is larger than that.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional

from api.graph.workflows import pharmacophore_scene as S
from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import BaseTool, DataIOCategory, ToolResult, ToolType
from .dock_library import (
    box_occupancy,
    empty_box_message,
    pdb_heavy_atoms,
    split_sdf_records,
)
from .visualization import MMCIF_TYPES

logger = logging.getLogger(__name__)

#: Poses featurised at once. The services are shared and this is I/O bound.
CONCURRENCY = 8

#: Most poses one model-building call will read.
#:
#: Sized by what the call costs rather than by what the maths needs: every pose
#: is a featurisation and an interaction profile, so this is the number of
#: service round trips, not the number of points clustered. More poses make the
#: model strictly better -- a feature's support is a proportion, so its
#: uncertainty falls as the square root of the count, and at 60 compounds the
#: 95% interval on a support is +/-12 points, which is wider than any
#: difference the PGK models showed.
MAX_POSES = 2000

#: Most compounds one screening call will take.
MAX_SCREEN = 200

FEATURE_TIMEOUT = 120.0
PLIP_TIMEOUT = 300.0

#: The box the features must fall inside for the receptor to be their frame.
#: Twice the 14 A radius `frame_fingerprint` needs backbone within, so this
#: refuses only what that would refuse anyway -- but with the distance that
#: says why.
FRAME_BOX_A = 28.0


def _rdkit_url() -> str:
    return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000").split(",")[0]


def _plip_url() -> str:
    return os.environ.get("PLIP_SERVICE_URL", "http://plip:8000").split(",")[0]


def _structure_format(storage: Any, ref: str) -> str:
    """``mmcif`` or ``pdb``, which is all the viewer needs to pick a parser."""
    try:
        data_type = (storage.get_data_type(ref) or "pdb").lower()
    except Exception:  # noqa: BLE001
        return "pdb"
    return "mmcif" if data_type in MMCIF_TYPES else "pdb"


SHOWN_NOTE = "The viewer now shows it over {receptor}, with a legend of its feature families."


async def _featurise_raw(sdf: str) -> dict[str, Any]:
    """Raw ``/pharmacophore-features`` payload (features + heavy_atom_positions)."""
    import httpx

    async with httpx.AsyncClient(timeout=FEATURE_TIMEOUT) as client:
        response = await client.post(
            f"{_rdkit_url()}/pharmacophore-features", json={"ligand_sdf": sdf}
        )
        response.raise_for_status()
        payload = response.json()
    if not payload.get("success"):
        raise ValueError(payload.get("error") or "featurisation returned nothing")
    return payload


async def _features_for(sdf: str) -> list[dict[str, Any]]:
    """Typed features of one posed ligand, from the rdkit service."""
    payload = await _featurise_raw(sdf)
    return list(payload.get("features") or [])


_DEFAULT_FEATURES_FOR = _features_for


async def _features_and_atoms_for(
    sdf: str,
) -> tuple[list[dict[str, Any]], Optional[list[list[float]]]]:
    """Return ``(features, heavy_atom_positions)`` while remaining compatible with ``_features_for`` mocks."""
    if _features_for is _DEFAULT_FEATURES_FOR:
        payload = await _featurise_raw(sdf)
        features = list(payload.get("features") or [])
        heavy = payload.get("heavy_atom_positions")
        return features, (list(heavy) if heavy is not None else None)
    features = await _features_for(sdf)
    return features, None


async def _contacts_for(complex_pdb: str, ligand: str = "LIG") -> tuple[dict, dict]:
    """PLIP's ligand-side and protein-side contact coordinates for one complex.

    The protein side is what gives a donor or acceptor its direction, and it is
    the reason this calls PLIP per pose rather than taking the fingerprint the
    docking step already has.
    """
    import httpx

    async with httpx.AsyncClient(timeout=PLIP_TIMEOUT) as client:
        response = await client.post(
            f"{_plip_url()}/interactions",
            json={
                "structures": [{"name": "complex", "content": complex_pdb}],
                "ligand": ligand,
            },
        )
        response.raise_for_status()
        payload = response.json()
    if not payload.get("success"):
        return {}, {}

    ligand_points: dict[str, list[float]] = {}
    partner_points: dict[str, list[float]] = {}
    for structure in payload.get("structures") or []:
        for entry in structure.get("ligands") or []:
            ligand_points.update(entry.get("contact_points") or {})
            for interaction in entry.get("interactions") or []:
                key = interaction.get("class_key") or interaction.get("key")
                point = interaction.get("protein_point")
                if key and point:
                    partner_points[key] = list(point)
    return ligand_points, partner_points


class PharmacophoreModelTool(BaseTool):
    """A 3D pharmacophore from a set of docked poses."""

    @property
    def name(self) -> str:
        return "pharmacophore_model"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return False

    @property
    def summary_template(self) -> str:
        return "Building a pharmacophore model..."

    def get_schema(self) -> dict[str, Any]:
        from api.graph.workflows import pharmacophore as P

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Build a 3D pharmacophore model from docked poses (from dock_library "
                    "or individual pose_refs) in a receptor frame: consensus H-bond donors/"
                    "acceptors with vectors, aromatics with ring planes, hydrophobes, and "
                    "receptor/water excluded volumes. Support is counted per compound; "
                    f"keeps up to max_features (default {P.DEFAULT_MAX_FEATURES}) and "
                    "records receptor coordinates so pharmacophore_compare can align models."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "poses_ref": {
                            "type": "string",
                            "description": "Multi-record SDF of docked poses from dock_library.",
                            "x-aevom-reference": {"data_type": "sdf"},
                        },
                        "pose_refs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Individual pose SDF references instead of poses_ref.",
                        },
                        "receptor_ref": {
                            "type": "string",
                            "description": "Receptor PDB giving the coordinate frame and excluded volumes.",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "chain": {"type": "string", "description": "Receptor chain (inferred if omitted)."},
                        "center_x": {"type": "number", "description": "Pocket center X (defaults to feature centroid)."},
                        "center_y": {"type": "number", "description": "Pocket center Y."},
                        "center_z": {"type": "number", "description": "Pocket center Z."},
                        "min_support": {
                            "type": "number",
                            "minimum": 0.05,
                            "maximum": 1.0,
                            "default": P.DEFAULT_MIN_SUPPORT,
                            "description": "Min fraction of compounds presenting a feature.",
                        },
                        "max_features": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "default": P.DEFAULT_MAX_FEATURES,
                            "description": "Max features kept, ranked by support then tightness.",
                        },
                        "tolerance_a": {
                            "type": "number",
                            "description": f"Fixed match radius in A (default: cluster spread clamped to [{P.MIN_TOLERANCE_A:g}, {P.MAX_TOLERANCE_A:g}]).",
                        },
                        "max_per_family": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Cap on features per family (default: round-robin across families).",
                        },
                        "min_required_features": {
                            "type": "integer",
                            "minimum": 1,
                            "default": P.DEFAULT_MIN_REQUIRED,
                            "description": "Min features a hit must match when screening.",
                        },
                        "excluded_volumes": {
                            "type": "boolean",
                            "default": True,
                            "description": "Include excluded volumes from pocket atoms and undisplaced waters.",
                        },
                        "keep_waters": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Water labels the receptor was built with, e.g. "
                                "'S/HOH53', as crystal_waters reported them. Each is "
                                "checked against the poses: one nothing displaces "
                                "becomes an excluded volume, one some compound "
                                "displaces is reported as displaceable."
                            ),
                        },
                        "ligand_resname": {
                            "type": "string",
                            "default": "LIG",
                            "description": "Residue name the poses carry in a complex.",
                        },
                        "description": {
                            "type": "string",
                            "description": "What this model is, for the stored artifact.",
                        },
                    },
                    "required": ["receptor_ref"],
                },
            },
        }

    async def _load_poses(self, arguments: dict[str, Any]) -> tuple[list[tuple[str, str]], list[str]]:
        """(compound, sdf) per pose, plus any warnings."""
        from api.storage.records import record_ref

        poses_ref = (arguments.get("poses_ref") or "").strip()
        pose_refs = list(arguments.get("pose_refs") or [])
        warnings: list[str] = []
        out: list[tuple[str, str]] = []

        if poses_ref:
            content, metadata = await self._storage.retrieve_with_metadata(poses_ref)
            blocks = split_sdf_records(content.decode("utf-8", "replace"))
            records = {
                int(r["record"]): r
                for r in (metadata or {}).get("records") or []
                if r.get("record")
            }
            for index, block in enumerate(blocks, start=1):
                row = records.get(index) or {}
                compound = row.get("compound") or f"record{index}"
                out.append((compound, block))
            if not records:
                warnings.append(
                    f"{poses_ref} carries no compound manifest, so each record is "
                    "counted as its own compound. Support is then per pose, not per "
                    "compound."
                )
            _ = record_ref  # referenced for the record-naming convention
        for ref in pose_refs:
            try:
                content = await self._storage.retrieve(ref)
            except (InvalidReferenceError, ArtifactNotFoundError):
                warnings.append(f"No pose '{ref}' in this session; it was skipped.")
                continue
            out.append((ref, content.decode("utf-8", "replace")))
        return out, warnings

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        import numpy as np

        from api.graph.workflows import pharmacophore as P
        from api.graph.workflows.crystal_waters import protein_chains
        from api.graph.workflows.pocket import PocketError, parse_structure

        if self._storage is None:
            return ToolResult.error("Storage is not available.")
        receptor_ref = (arguments.get("receptor_ref") or "").strip()
        if not receptor_ref:
            return ToolResult.invalid_arguments("receptor_ref is required.")
        if not arguments.get("poses_ref") and not arguments.get("pose_refs"):
            return ToolResult.invalid_arguments(
                "Give the poses as 'poses_ref' (what dock_library stored) or as "
                "'pose_refs'."
            )

        try:
            receptor_text = (await self._storage.retrieve(receptor_ref)).decode(
                "utf-8", "replace"
            )
        except (InvalidReferenceError, ArtifactNotFoundError):
            return ToolResult.invalid_arguments(
                f"No receptor '{receptor_ref}' in this session."
            )
        try:
            model = parse_structure(receptor_text, receptor_ref)
        except PocketError as exc:
            return ToolResult.invalid_arguments(str(exc))

        chains = protein_chains(model)
        if not chains:
            return ToolResult.invalid_arguments(
                f"{receptor_ref} has no protein chain, so it cannot be a receptor."
            )
        chain = (arguments.get("chain") or "").strip() or chains[0]
        if chain not in chains:
            return ToolResult.invalid_arguments(
                f"{receptor_ref} has no chain '{chain}'; it has {', '.join(chains)}."
            )

        try:
            poses, warnings = await self._load_poses(arguments)
        except (InvalidReferenceError, ArtifactNotFoundError):
            return ToolResult.invalid_arguments(
                f"No pose set '{arguments.get('poses_ref')}' in this session."
            )
        if not poses:
            return ToolResult.invalid_arguments(
                "No poses could be read, so there is nothing to model."
            )
        if len(poses) > MAX_POSES:
            return ToolResult.invalid_arguments(
                f"{len(poses)} poses exceeds the {MAX_POSES} per call limit. Build the "
                "model from the best-scoring subset."
            )

        resname = (arguments.get("ligand_resname") or "LIG").strip().upper()
        featurised: list[P.PoseFeatures] = []
        failures: list[str] = []
        semaphore = asyncio.Semaphore(CONCURRENCY)

        async def one(compound: str, sdf: str) -> None:
            async with semaphore:
                try:
                    features, heavy_atoms = await _features_and_atoms_for(sdf)
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{compound}: {exc}")
                    return
                if not features:
                    failures.append(f"{compound}: no features were perceived")
                    return
                contacts, partners = {}, {}
                try:
                    complex_pdb = _complex_from(receptor_text, sdf, resname)
                    if complex_pdb:
                        contacts, partners = await _contacts_for(complex_pdb, resname)
                except Exception as exc:  # noqa: BLE001
                    # A missing direction is a recorded None, not a failed pose.
                    logger.warning("Contacts for %s failed: %s", compound, exc)
                featurised.append(
                    P.PoseFeatures(
                        compound=compound, label=compound, features=features,
                        contact_points=contacts, partner_points=partners,
                        heavy_atoms=heavy_atoms or [],
                    )
                )

        await asyncio.gather(*(one(c, s) for c, s in poses))

        if not featurised:
            return ToolResult.error(
                "No pose could be featurised. " + "; ".join(failures[:3])
            )

        points = [
            np.asarray(f["position"], dtype=float)
            for pose in featurised for f in pose.features
        ]
        default_center = np.mean(points, axis=0) if points else np.zeros(3)
        center = np.array([
            arguments.get("center_x", default_center[0]),
            arguments.get("center_y", default_center[1]),
            arguments.get("center_z", default_center[2]),
        ], dtype=float)

        # The poses and the receptor have to be in one frame. When they are
        # not, `build` fails later with "no frame to record", which names the
        # symptom rather than the cause; say the cause here, where the distance
        # that proves it is still to hand.
        site = (float(center[0]), float(center[1]), float(center[2]))
        occupancy = box_occupancy(pdb_heavy_atoms(receptor_text), site, FRAME_BOX_A)
        if occupancy["atoms"] and not occupancy["inside"]:
            return ToolResult.invalid_arguments(
                empty_box_message(receptor_ref, site, FRAME_BOX_A, occupancy)
                + "\n\nThe poses were docked somewhere this receptor is not, so "
                "no pharmacophore built from them would describe this pocket."
            )

        try:
            built = P.build(
                featurised, model, chain, center,
                receptor_ref=receptor_ref,
                min_support=float(arguments.get("min_support", P.DEFAULT_MIN_SUPPORT)),
                max_features=int(arguments.get("max_features", P.DEFAULT_MAX_FEATURES)),
                tolerance_a=arguments.get("tolerance_a"),
                max_per_family=arguments.get("max_per_family"),
                with_exclusions=bool(arguments.get("excluded_volumes", True)),
                keep_waters=list(arguments.get("keep_waters") or []),
                min_required_features=int(
                    arguments.get("min_required_features", P.DEFAULT_MIN_REQUIRED)
                ),
            )
        except (P.PharmacophoreError, ValueError, TypeError) as exc:
            return ToolResult.invalid_arguments(str(exc))

        built["warnings"] = warnings
        built["failed"] = failures[:20]

        if not built["features"]:
            return ToolResult.text(
                "No feature was shared by enough of the compounds to enter a model. "
                f"{len(featurised)} pose(s) were featurised and "
                f"{built['below_support']} candidate feature(s) fell below "
                f"min_support={built['thresholds']['min_support']:g}. Lower "
                "min_support, or check that the poses are all in one receptor.",
                metadata=built,
            )

        model_ref = await self._storage.store(
            data_type="pharmacophore",
            content=json.dumps(built, indent=2).encode("utf-8"),
            metadata={
                "source": self.name,
                "receptor_ref": receptor_ref,
                "frame": built["frame"],
                "features": len(built["features"]),
                "compounds": len(built["compounds"]),
            },
            description=(
                arguments.get("description")
                or f"Pharmacophore of {len(built['compounds'])} compound(s) in {receptor_ref}"
            ),
        )
        pml_ref = await self._storage.store(
            data_type="text",
            content=P.to_pml(built, name=receptor_ref).encode("utf-8"),
            metadata={"source": self.name, "model_ref": model_ref, "format": "pml"},
            description=f"LigandScout PML export of {model_ref}",
        )
        built["model_ref"] = model_ref
        built["pml_ref"] = pml_ref
        scene = S.build_scene(
            built, receptor_text,
            receptor_format=_structure_format(self._storage, receptor_ref),
            receptor_ref=receptor_ref, model_ref=model_ref,
            label=f"Pharmacophore: {receptor_ref}", source=self.name,
        )
        return ToolResult.text(
            describe_model(built) + "\n" + SHOWN_NOTE.format(receptor=receptor_ref),
            metadata={**built, "visualization_events": [scene]},
        )


def _complex_from(receptor_pdb: str, pose_sdf: str, resname: str = "LIG") -> str:
    """Receptor plus one pose as a single PDB a profiler will read.

    The receptor's terminator records go first: a parser stops at ``END``, so a
    ligand appended after it profiles as a pose that touches nothing.
    """
    lines = [
        line for line in receptor_pdb.splitlines()
        if not line.startswith(("END", "CONECT", "MASTER"))
    ]
    records = pose_sdf.splitlines()
    if len(records) < 4:
        return ""
    try:
        count = int(records[3][0:3])
    except (ValueError, IndexError):
        return ""
    serial = 1
    for line in records[4:4 + count]:
        try:
            x, y, z = float(line[0:10]), float(line[10:20]), float(line[20:30])
        except (ValueError, IndexError):
            continue
        element = line[31:34].strip()
        if element == "H":
            continue
        lines.append(
            f"HETATM{serial:5d} {element:<3} {resname:>3} Z 901    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}"
        )
        serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def describe_model(model: dict[str, Any]) -> str:
    """The model as a table a chemist can read, then what to do with it."""
    lines = [
        f"Pharmacophore from {model['poses']} pose(s) of "
        f"{len(model['compounds'])} compound(s) in {model['frame']['receptor_ref']} "
        f"chain {model['frame']['chain']}.",
        f"{len(model['features'])} feature(s) kept, "
        f"{len(model['dropped'])} dropped beyond max_features, "
        f"{model['below_support']} below min_support "
        f"{model['thresholds']['min_support']:g}.",
        "",
        f"{'#':<3}{'family':<13}{'support':>9}{'tol':>6}{'spread':>8}  residues",
    ]
    for feature in model["features"]:
        direction = ""
        if feature.get("projected_point"):
            direction = " ->partner"
        elif feature.get("normal"):
            direction = " (plane)"
        lines.append(
            f"{feature['index']:<3}{feature['family']:<13}"
            f"{feature['support']:>4}/{feature['of']:<4}"
            f"{feature['tolerance_a']:>6.1f}{feature['spread_a']:>8.2f}  "
            f"{', '.join(feature['residues'][:4])}{direction}"
        )

    families = {f["family"] for f in model["features"]}
    if len(families) == 1 and len(model["features"]) > 1:
        only = next(iter(families))
        lines.append("")
        lines.append(
            f"Every feature of this model is {only}, which is weak evidence "
            "rather than a strong model: a pharmacophore with one family has no "
            "directional content, so it cannot tell a compound that engages the "
            "pocket from one that merely occupies it."
            + (
                " RDKit also emits a hydrophobic feature per aromatic carbon, so "
                "several hydrophobics a few angstroms apart are often one patch "
                "counted repeatedly."
                if only == "hydrophobic" else ""
            )
            + " Lower min_support to admit the other families, or check that the "
            "poses are in the pocket this receptor's residues describe."
        )

    kept = len(model["features"])
    below = model.get("below_support", 0)
    if kept and below >= 20 * kept:
        lines.append("")
        lines.append(
            f"{below} candidate feature(s) fell below min_support against "
            f"{kept} kept. A ratio that wide means the compounds agree on almost "
            "nothing, which is what a diverse library docked into a large box "
            "looks like; treat the kept features as the few places they happen "
            "to overlap rather than as a consensus."
        )

    if model.get("waters"):
        lines.append("")
        lines.append("Waters:")
        for water in model["waters"]:
            state = "displaced by a pose" if water["displaced"] else "never displaced, so excluded"
            lines.append(f"  {water['label']}: {state}")

    if model.get("excluded_volumes"):
        kinds: dict[str, int] = {}
        for volume in model["excluded_volumes"]:
            kinds[volume["kind"]] = kinds.get(volume["kind"], 0) + 1
        lines.append("")
        lines.append(
            "Excluded volumes: "
            + ", ".join(f"{count} from the {kind}" for kind, count in sorted(kinds.items()))
        )

    if model.get("failed"):
        lines.append("")
        lines.append(f"{len(model['failed'])} pose(s) could not be featurised:")
        for failure in model["failed"][:5]:
            lines.append(f"  {failure[:140]}")

    for warning in model.get("warnings") or []:
        lines.append("")
        lines.append(f"Note: {warning}")

    if model.get("model_ref"):
        lines.append("")
        lines.append(
            f"Stored as {model['model_ref']} (PML export {model.get('pml_ref')}). "
            "Compare it with another target's model using pharmacophore_compare, or "
            "rank compounds against it with pharmacophore_screen -- which reports "
            "each pose's reference, so one can be shown over the model without "
            "hunting for its record number."
        )
    return "\n".join(lines)


class PharmacophoreCompareTool(BaseTool):
    """Two pharmacophores side by side, and the selectivity model between them."""

    @property
    def name(self) -> str:
        return "pharmacophore_compare"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return False

    @property
    def summary_template(self) -> str:
        return "Comparing two pharmacophore models..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Compare an on-target pharmacophore with an off-target one and "
                    "produce a selectivity model: the features a selective ligand must "
                    "present, the features it should avoid presenting, and the ones "
                    "both pockets share.\n\n"
                    "Selectivity is positive and negative design together. The "
                    "on-target's unmatched features are what to build; the "
                    "off-target's unmatched features become excluded volumes, because "
                    "the way to miss the off-target is to put nothing where it wants "
                    "something.\n\n"
                    "Two models built from two different crystals have coordinates tens "
                    "of angstroms apart even when they describe the same pocket, so "
                    "this refuses to compare them unless it can superpose the two "
                    "pockets first -- pass both receptors and it will. A comparison it "
                    "cannot ground is an error, never a number.\n\n"
                    "Also reports each shared feature's spread in both pockets: a "
                    "feature one pocket holds much more tightly is a narrower "
                    "sub-pocket, which is what a selectivity-determining substitution "
                    "looks like from here."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_model_ref": {
                            "type": "string",
                            "description": (
                                "The on-target's pharmacophore, from "
                                "pharmacophore_model."
                            ),
                            "x-aevom-reference": {"data_type": "pharmacophore"},
                        },
                        "counter_model_ref": {
                            "type": "string",
                            "description": "The off-target's pharmacophore.",
                            "x-aevom-reference": {"data_type": "pharmacophore"},
                        },
                        "target_receptor_ref": {
                            "type": "string",
                            "description": (
                                "The on-target receptor. Needed when the two models "
                                "are in different frames, which is the usual case."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "counter_receptor_ref": {
                            "type": "string",
                            "description": "The off-target receptor.",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "description": {
                            "type": "string",
                            "description": "What this comparison is, for the stored model.",
                        },
                    },
                    "required": ["target_model_ref", "counter_model_ref"],
                },
            },
        }

    async def _model(self, ref: str) -> dict[str, Any]:
        content = await self._storage.retrieve(ref)
        return json.loads(content.decode("utf-8"))

    async def _receptor(self, ref: str) -> tuple[str, Any]:
        """The receptor's text, for the viewer, and its parsed model."""
        from api.graph.workflows.pocket import parse_structure

        if not ref:
            return "", None
        text = (await self._storage.retrieve(ref)).decode("utf-8", "replace")
        return text, parse_structure(text, ref)

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        from api.graph.workflows import pharmacophore as P
        from api.graph.workflows.pocket import PocketError

        if self._storage is None:
            return ToolResult.error("Storage is not available.")
        target_ref = (arguments.get("target_model_ref") or "").strip()
        counter_ref = (arguments.get("counter_model_ref") or "").strip()
        if not target_ref or not counter_ref:
            return ToolResult.invalid_arguments(
                "Both target_model_ref and counter_model_ref are required."
            )

        try:
            target = await self._model(target_ref)
            counter = await self._model(counter_ref)
        except (InvalidReferenceError, ArtifactNotFoundError) as exc:
            return ToolResult.invalid_arguments(f"No such pharmacophore model: {exc}")
        except json.JSONDecodeError as exc:
            return ToolResult.invalid_arguments(
                f"A model could not be read as a pharmacophore: {exc}"
            )
        for ref, model in ((target_ref, target), (counter_ref, counter)):
            if "features" not in model or "frame" not in model:
                return ToolResult.invalid_arguments(
                    f"{ref} is not a pharmacophore model; use pharmacophore_model to "
                    "build one."
                )

        target_receptor_ref = (
            (arguments.get("target_receptor_ref") or "").strip()
            or target["frame"].get("receptor_ref", "")
        )
        counter_receptor_ref = (
            (arguments.get("counter_receptor_ref") or "").strip()
            or counter["frame"].get("receptor_ref", "")
        )
        try:
            try:
                target_text, target_model = await self._receptor(target_receptor_ref)
            except (InvalidReferenceError, ArtifactNotFoundError):
                target_text, target_model = "", None
            try:
                _, counter_model = await self._receptor(counter_receptor_ref)
            except (InvalidReferenceError, ArtifactNotFoundError):
                counter_model = None
        except PocketError as exc:
            return ToolResult.invalid_arguments(str(exc))

        try:
            result = P.compare(
                target, counter,
                target_model=target_model, counter_model=counter_model,
                target_chain=target["frame"].get("chain", ""),
                counter_chain=counter["frame"].get("chain", ""),
            )
        except P.PharmacophoreError as exc:
            return ToolResult.invalid_arguments(str(exc))

        selectivity = {
            "features": result["selectivity"]["required"],
            "excluded_volumes": (
                result["selectivity"]["excluded_volumes"]
                + list(target.get("excluded_volumes") or [])
            ),
            "frame": target["frame"],
            "compounds": target.get("compounds", []),
            "poses": target.get("poses", 0),
            "thresholds": target.get("thresholds", {}),
            "min_required_features": min(
                target.get("min_required_features", 3),
                max(len(result["selectivity"]["required"]), 1),
            ),
            "derived_from": {
                "target_model_ref": target_ref,
                "counter_model_ref": counter_ref,
                "fit": result["fit"],
            },
            "dropped": [],
            "waters": target.get("waters", []),
        }
        model_ref = None
        if selectivity["features"]:
            model_ref = await self._storage.store(
                data_type="pharmacophore",
                content=json.dumps(selectivity, indent=2).encode("utf-8"),
                metadata={
                    "source": self.name,
                    "target_model_ref": target_ref,
                    "counter_model_ref": counter_ref,
                    "features": len(selectivity["features"]),
                },
                description=(
                    arguments.get("description")
                    or f"Selectivity pharmacophore: {target_ref} over {counter_ref}"
                ),
            )
        report = {**result, "selectivity_model_ref": model_ref,
                  "target_model_ref": target_ref, "counter_model_ref": counter_ref}
        text = describe_comparison(report)
        metadata: dict[str, Any] = dict(report)
        if target_text:
            # Drawn in the target's frame, which is the one every position in
            # the comparison was put into.
            metadata["visualization_events"] = [S.build_scene(
                target, target_text,
                receptor_format=_structure_format(self._storage, target_receptor_ref),
                receptor_ref=target_receptor_ref,
                model_ref=model_ref or target_ref,
                label=f"Selectivity: {target_ref} over {counter_ref}",
                source=self.name,
                features=S.comparison_features(target, result),
            )]
            text += "\n" + SHOWN_NOTE.format(receptor=target_receptor_ref)
        return ToolResult.text(text, metadata=metadata)


def describe_comparison(report: dict[str, Any]) -> str:
    """How the two models were grounded, then what differs."""
    fit = report["fit"]
    if fit.get("same_frame"):
        head = "Both models are in the same receptor frame, so their coordinates are directly comparable."
    else:
        head = (
            f"The two models are in different frames, so the pockets were superposed "
            f"first: {fit['atoms']} atoms of the {fit['scope']} at "
            f"{fit['rms_a']:.2f} A RMS, sequence identity {fit['identity']:.2f}."
        )

    lines = [
        head,
        "",
        f"Shared: {len(report['shared'])}   "
        f"on-target only: {len(report['target_only'])}   "
        f"off-target only: {len(report['counter_only'])}   "
        f"Jaccard {report['jaccard']:.2f}",
    ]
    if report.get("mean_shared_gap_a") is not None:
        lines.append(
            f"Shared features agree to {report['mean_shared_gap_a']:.2f} A on average."
        )

    if report["target_only"]:
        lines.append("")
        lines.append("Present it (the on-target wants these and the off-target does not):")
        for feature in report["target_only"]:
            lines.append(
                f"  {feature['family']:<12} support {feature['support']}/{feature['of']}"
                f"  tol {feature['tolerance_a']:.1f} A  "
                f"{', '.join(feature['residues'][:4])}"
            )

    if report["counter_only"]:
        lines.append("")
        lines.append("Avoid it (the off-target wants these, so they are now excluded volumes):")
        for feature in report["counter_only"]:
            lines.append(
                f"  {feature['family']:<12} support {feature['support']}/{feature['of']}"
                f"  {', '.join(feature['residues'][:4])}"
            )

    tightened = [
        s for s in report["shared"]
        if s.get("spread_ratio") and s["spread_ratio"] >= 1.5
    ]
    if tightened:
        lines.append("")
        lines.append("Shared, but held more tightly by the on-target -- a narrower sub-pocket:")
        for entry in tightened:
            lines.append(
                f"  {entry['family']:<12} spread {entry['target_spread_a']:.2f} A vs "
                f"{entry['counter_spread_a']:.2f} A ({entry['spread_ratio']:.1f}x)  "
                f"{', '.join(entry['target_residues'][:3])}"
            )

    if report.get("selectivity_model_ref"):
        lines.append("")
        lines.append(
            f"Selectivity model stored as {report['selectivity_model_ref']}. Rank a "
            f"library against it with "
            f"pharmacophore_screen(model_ref='{report['selectivity_model_ref']}', ...)."
        )
    elif not report["target_only"]:
        lines.append("")
        lines.append(
            "No selectivity model was stored: the on-target asks for nothing the "
            "off-target does not also ask for. On this evidence the two pockets are "
            "not distinguishable by pharmacophore, and selectivity would have to come "
            "from the shared features' geometry rather than from their presence."
        )
    return "\n".join(lines)


class PharmacophoreScreenTool(BaseTool):
    """Rank compounds by how well they present a pharmacophore."""

    @property
    def name(self) -> str:
        return "pharmacophore_screen"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return False

    @property
    def batch_argument(self) -> Optional[str]:
        return "smiles"

    @property
    def max_response_tokens(self) -> int:
        return 3000

    @property
    def summary_template(self) -> str:
        return "Screening against a pharmacophore..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Score and rank compounds against a 3D pharmacophore model. "
                    "Pass poses_ref to score docked poses directly in the receptor frame "
                    "(feature match, H-bond vectors, all-atom excluded volumes), or pass "
                    "smiles to filter undocked compounds via multi-conformer 3D alignment. "
                    "Partial matches count down to min_required_features."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_ref": {
                            "type": "string",
                            "description": "Pharmacophore model from pharmacophore_model or pharmacophore_compare.",
                            "x-aevom-reference": {"data_type": "pharmacophore"},
                        },
                        "poses_ref": {
                            "type": "string",
                            "description": "Docked poses SDF from dock_library (scored directly in pocket frame).",
                            "x-aevom-reference": {"data_type": "sdf"},
                        },
                        "smiles": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": f"Undocked SMILES to filter (up to {MAX_SCREEN}).",
                        },
                        "names": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Compound names matching smiles.",
                        },
                        "engine": {
                            "type": "string",
                            "enum": ["rdkit", "pharao"],
                            "default": "rdkit",
                            "description": "'rdkit' (3D multi-conformer Kabsch + exclusions/vectors) or 'pharao' (Gaussian overlap).",
                        },
                        "num_conformers": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 25,
                            "description": "Max ETKDGv3 conformers per undocked compound (default 25).",
                        },
                        "top": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100,
                            "default": 25,
                            "description": "Ranked rows to show.",
                        },
                    },
                    "required": ["model_ref"],
                },
            },
        }

    async def _top_pose_scene(
        self, model: dict[str, Any], model_ref: str, poses_ref: str,
        poses_receptor: Optional[str], rows: list[dict[str, Any]], blocks: list[str],
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """The model with its best pose over it, and a note when it cannot be.

        The best pose is the top-ranked one that passes, or the top-ranked one
        when none does: a near-miss shown against the features it missed is
        the next most useful picture.
        """
        if not rows:
            return None, None
        frame_receptor = (model.get("frame") or {}).get("receptor_ref", "")
        if poses_receptor and frame_receptor and poses_receptor != frame_receptor:
            return None, (
                f"Not shown in the viewer: the poses were docked into {poses_receptor} "
                f"but the model is in the frame of {frame_receptor}, so the pose "
                "would sit away from the features it is scored against."
            )
        if not frame_receptor:
            return None, None
        try:
            receptor_text = (await self._storage.retrieve(frame_receptor)).decode(
                "utf-8", "replace"
            )
        except (InvalidReferenceError, ArtifactNotFoundError):
            return None, (
                f"Not shown in the viewer: the model's receptor {frame_receptor} is "
                "no longer in this session."
            )
        best = next((r for r in rows if r["passes"]), rows[0])
        record = int(best["record"])
        pose_ref = f"{poses_ref}:{record}"
        ligand = S.ligand_layer(
            pose_ref, best["name"], blocks[record - 1], best,
            affinity_kcal_mol=best.get("affinity_kcal_mol"),
        )
        scene = S.build_scene(
            model, receptor_text,
            receptor_format=_structure_format(self._storage, frame_receptor),
            receptor_ref=frame_receptor, model_ref=model_ref,
            label=f"{best['name']} on {model_ref}", source=self.name,
            ligands=[ligand],
        )
        return scene, (
            f"The viewer shows {best['name']} ({pose_ref}) over {model_ref}; "
            "visualize_pharmacophore overlays any other pose."
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        import httpx

        from api.graph.workflows import pharmacophore as P

        if self._storage is None:
            return ToolResult.error("Storage is not available.")
        model_ref = (arguments.get("model_ref") or "").strip()
        if not model_ref:
            return ToolResult.invalid_arguments("model_ref is required.")
        poses_ref = (arguments.get("poses_ref") or "").strip()
        smiles = list(arguments.get("smiles") or [])
        if not poses_ref and not smiles:
            return ToolResult.invalid_arguments(
                "Give 'poses_ref' to score docked poses, or 'smiles' to filter "
                "undocked compounds."
            )
        if len(smiles) > MAX_SCREEN:
            return ToolResult.invalid_arguments(
                f"{len(smiles)} compounds exceeds the {MAX_SCREEN} per call limit."
            )

        try:
            model = json.loads((await self._storage.retrieve(model_ref)).decode("utf-8"))
        except (InvalidReferenceError, ArtifactNotFoundError):
            return ToolResult.invalid_arguments(
                f"No pharmacophore '{model_ref}' in this session."
            )
        except json.JSONDecodeError as exc:
            return ToolResult.invalid_arguments(f"{model_ref} is not a model: {exc}")
        if not model.get("features"):
            return ToolResult.invalid_arguments(
                f"{model_ref} has no features, so nothing can be screened against it."
            )

        top = int(arguments.get("top", 25))

        if poses_ref:
            try:
                content, metadata = await self._storage.retrieve_with_metadata(poses_ref)
            except (InvalidReferenceError, ArtifactNotFoundError):
                return ToolResult.invalid_arguments(
                    f"No pose set '{poses_ref}' in this session."
                )
            blocks = split_sdf_records(content.decode("utf-8", "replace"))
            records = {
                int(r["record"]): r
                for r in (metadata or {}).get("records") or [] if r.get("record")
            }
            rows, failures = [], []
            semaphore = asyncio.Semaphore(CONCURRENCY)

            async def one(index: int, block: str) -> None:
                async with semaphore:
                    name = (records.get(index) or {}).get("compound") or f"record{index}"
                    try:
                        features, heavy_atoms = await _features_and_atoms_for(block)
                    except Exception as exc:  # noqa: BLE001
                        failures.append({"name": name, "error": str(exc)})
                        return
                    scored = P.score_pose(model, features, heavy_atoms=heavy_atoms)
                    scored["name"] = name
                    scored["record"] = index
                    scored["ref"] = f"{poses_ref}:{index}"
                    scored["affinity_kcal_mol"] = (
                        records.get(index) or {}
                    ).get("affinity_kcal_mol")
                    rows.append(scored)

            await asyncio.gather(
                *(one(i, b) for i, b in enumerate(blocks, start=1))
            )
            if not rows:
                return ToolResult.error(
                    "No pose could be featurised. "
                    + "; ".join(f["error"] for f in failures[:3])
                )
            rows.sort(key=lambda r: (-r["weighted_fit"], -r["num_matched"], r["name"]))
            report = {
                "mode": "poses",
                "model_ref": model_ref,
                "poses_ref": poses_ref,
                "num_features": len(model["features"]),
                "min_required_features": model.get("min_required_features", 3),
                "screened": len(rows),
                "hits": sum(1 for r in rows if r["passes"]),
                "failures": failures[:20],
                "results": rows,
            }
            text = describe_screen(report, top)
            scene, note = await self._top_pose_scene(
                model, model_ref, poses_ref, (metadata or {}).get("receptor_ref"),
                rows, blocks,
            )
            if note:
                text += "\n" + note
            if scene is not None:
                report = {**report, "visualization_events": [scene]}
            return ToolResult.text(text, metadata=report)

        names = list(arguments.get("names") or [])
        default = [f"cmp{i + 1:04d}" for i in range(len(smiles))]
        names = (names + default)[:len(smiles)] if names else default
        payload: dict[str, Any] = {
            "model": model,
            "molecules": [
                {"name": n, "smiles": s} for n, s in zip(names, smiles)
            ],
            "engine": arguments.get("engine", "rdkit"),
        }
        if arguments.get("num_conformers") is not None:
            payload["num_conformers"] = int(arguments["num_conformers"])
        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                response = await client.post(
                    f"{_rdkit_url()}/pharmacophore-screen", json=payload
                )
                response.raise_for_status()
                result = response.json()
        except Exception as exc:  # noqa: BLE001
            return ToolResult.error(f"The screen could not be run: {exc}")
        if not result.get("success"):
            return ToolResult.error(
                result.get("error") or "the screen returned nothing"
            )

        report = {
            "mode": "smiles",
            "model_ref": model_ref,
            "engine": result.get("engine"),
            "available_engines": result.get("available_engines", []),
            "num_features": result.get("num_features", 0),
            "min_required_features": result.get("min_required_features", 3),
            "num_conformers": result.get("num_conformers", 25),
            "dropped_features": result.get("dropped_features", []),
            "screened": result.get("screened", 0),
            "hits": result.get("hits", 0),
            "failures": result.get("failures", [])[:20],
            "results": result.get("results", []),
        }
        return ToolResult.text(describe_screen(report, top), metadata=report)


def describe_screen(report: dict[str, Any], top: int) -> str:
    """The ranking, and what the number in it does and does not mean."""
    rows = report["results"]
    if report["mode"] == "poses":
        head = (
            f"Scored {report['screened']} docked pose(s) against "
            f"{report['num_features']} feature(s) of {report['model_ref']} by "
            f"position. {report['hits']} present at least "
            f"{report['min_required_features']} feature(s) without clashing."
        )
        header = (
            f"{'compound':<14}{'matched':>9}{'fit':>7}{'clash':>7}{'affinity':>10}"
            "  pose"
        )
    else:
        dropped = report.get("dropped_features") or []
        dropped_note = (
            f"\nNote: {len(dropped)} model feature(s) were not representable in "
            f"the {report['engine']} engine ("
            + ", ".join(str(d.get("family", "?")) for d in dropped)
            + ")."
            if dropped else ""
        )
        head = (
            f"Filtered {report['screened']} undocked compound(s) against "
            f"{report['num_features']} feature(s) of {report['model_ref']} using the "
            f"{report['engine']} engine. {report['hits']} could present at least "
            f"{report['min_required_features']} of them.{dropped_note}\n"
            "This asks whether a molecule's 3D conformers permit the features "
            "without excluded-volume clashes, not whether it binds; dock the ones that pass."
        )
        header = f"{'compound':<14}{'matched':>9}{'fit':>7}  note"

    lines = [head, "", header]
    for row in rows[:top]:
        if report["mode"] == "poses":
            affinity = row.get("affinity_kcal_mol")
            lines.append(
                f"{row['name']:<14}{row['num_matched']:>4}/{row['num_features']:<4}"
                f"{row['fit']:>7.2f}{row['clashes']:>7}"
                + (f"{affinity:>10.2f}" if affinity is not None else f"{'-':>10}")
                # The reference that shows this pose, so picking one out of the
                # ranking is a copy rather than a search for its record number.
                + f"  {row.get('ref', '')}"
            )
        else:
            lines.append(
                f"{row['name']:<14}{row['num_matched']:>4}/{row['num_features']:<4}"
                f"{row['fit']:>7.2f}  {row.get('reason', '')[:60]}"
            )
    if len(rows) > top:
        lines.append(f"... and {len(rows) - top} more.")

    if report.get("failures"):
        lines.append("")
        lines.append(f"{len(report['failures'])} could not be scored:")
        for failure in report["failures"][:5]:
            lines.append(f"  {failure.get('name')}: {str(failure.get('error'))[:120]}")

    if report["mode"] == "poses" and rows:
        lines.append("")
        lines.append(
            "Ranked on weighted fit, which counts a feature by how many compounds "
            "showed it. A pose with a clash fails however many features it matched."
        )
        lines.append(
            f"Show any row over the model with visualize_pharmacophore("
            f"model_ref='{report['model_ref']}', pose_refs=['{rows[0].get('ref', '')}'])."
        )
    return "\n".join(lines)


class VisualizePharmacophoreTool(BaseTool):
    """Show a pharmacophore over its receptor, optionally with posed ligands on it."""

    @property
    def name(self) -> str:
        return "visualize_pharmacophore"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.INPUT_RETRIEVES

    @property
    def is_async(self) -> bool:
        return False

    @property
    def summary_template(self) -> str:
        return "Showing pharmacophore {model_ref}..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Show a pharmacophore model in the 3D viewer: its features as "
                    "translucent spheres coloured by family over the receptor it was "
                    "built in, hydrogen-bond directions as arrows, aromatic ring "
                    "planes as discs, and its excluded volumes in grey, with a "
                    "legend.\n\n"
                    "pharmacophore_model, pharmacophore_compare and "
                    "pharmacophore_screen already show their result; use this to "
                    "show a model again, or to superpose docked poses on it. Each "
                    "pose is scored against the model and drawn with the features "
                    "it matched and missed and any excluded volume it clashes "
                    "with.\n\n"
                    "Poses must be in the model's receptor frame -- what docking "
                    "into that receptor produces. A pose docked into a different "
                    "receptor is refused, because it would sit away from the "
                    "features it is scored against."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_ref": {
                            "type": "string",
                            "description": (
                                "The pharmacophore, from pharmacophore_model or "
                                "pharmacophore_compare."
                            ),
                            "x-aevom-reference": {"data_type": "pharmacophore"},
                        },
                        "pose_refs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": S.MAX_LIGANDS,
                            "description": (
                                f"Up to {S.MAX_LIGANDS} docked poses to superpose, "
                                "e.g. one record of a dock_library pose set "
                                "('sdf_ab12:7')."
                            ),
                        },
                        "receptor_ref": {
                            "type": "string",
                            "description": (
                                "The receptor to draw. Defaults to the one the model "
                                "was built in."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "label": {
                            "type": "string",
                            "description": "Display label for the viewer.",
                        },
                    },
                    "required": ["model_ref"],
                },
            },
        }

    async def _pose_receptor(self, metadata: dict[str, Any]) -> Optional[str]:
        """The receptor a pose was docked into, from it or the set it came from."""
        if metadata.get("receptor_ref"):
            return str(metadata["receptor_ref"])
        parent = metadata.get("parent_ref")
        if not parent:
            return None
        try:
            described = await self._storage.describe(parent)
        except (InvalidReferenceError, ArtifactNotFoundError):
            return None
        return (described.get("metadata") or {}).get("receptor_ref") or None

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        from api.graph.workflows import pharmacophore as P

        if self._storage is None:
            return ToolResult.error("Storage is not available.")
        model_ref = (arguments.get("model_ref") or "").strip()
        if not model_ref:
            return ToolResult.invalid_arguments("model_ref is required.")
        pose_refs = [str(r).strip() for r in arguments.get("pose_refs") or [] if str(r).strip()]
        if len(pose_refs) > S.MAX_LIGANDS:
            return ToolResult.invalid_arguments(
                f"{len(pose_refs)} poses exceeds the {S.MAX_LIGANDS} one view can "
                "overlay legibly. Pick the ones worth comparing."
            )

        try:
            model = json.loads((await self._storage.retrieve(model_ref)).decode("utf-8"))
        except (InvalidReferenceError, ArtifactNotFoundError):
            return ToolResult.invalid_arguments(f"No pharmacophore '{model_ref}' in this session.")
        except json.JSONDecodeError as exc:
            return ToolResult.invalid_arguments(f"{model_ref} is not a model: {exc}")
        if "features" not in model or "frame" not in model:
            return ToolResult.invalid_arguments(
                f"{model_ref} is not a pharmacophore model; use pharmacophore_model "
                "to build one."
            )

        frame_receptor = model["frame"].get("receptor_ref", "")
        receptor_ref = (arguments.get("receptor_ref") or "").strip() or frame_receptor
        if not receptor_ref:
            return ToolResult.invalid_arguments(
                f"{model_ref} does not name the receptor it was built in; pass "
                "receptor_ref."
            )
        try:
            receptor_text = (await self._storage.retrieve(receptor_ref)).decode(
                "utf-8", "replace"
            )
        except (InvalidReferenceError, ArtifactNotFoundError):
            return ToolResult.invalid_arguments(f"No receptor '{receptor_ref}' in this session.")

        warnings: list[str] = []
        ligands: list[dict[str, Any]] = []
        for ref in pose_refs:
            try:
                content, metadata = await self._storage.retrieve_with_metadata(ref)
            except (InvalidReferenceError, ArtifactNotFoundError):
                return ToolResult.invalid_arguments(f"No pose '{ref}' in this session.")
            docked_into = await self._pose_receptor(metadata or {})
            if docked_into and frame_receptor and docked_into != frame_receptor:
                return ToolResult.invalid_arguments(
                    f"{ref} was docked into {docked_into}, but {model_ref} is in the "
                    f"frame of {frame_receptor}. Its coordinates are not comparable "
                    "with the model's; dock it into that receptor first."
                )
            if not docked_into:
                warnings.append(
                    f"{ref} does not record the receptor it was docked into, so it is "
                    f"assumed to be in the frame of {frame_receptor or receptor_ref}."
                )
            blocks = split_sdf_records(content.decode("utf-8", "replace"))
            if not blocks:
                return ToolResult.invalid_arguments(f"{ref} holds no SDF record.")
            if len(blocks) > 1:
                warnings.append(
                    f"{ref} holds {len(blocks)} records; only the first is shown. "
                    f"Pass '{ref}:N' for record N."
                )
            sdf = blocks[0]
            name = (metadata or {}).get("compound") or ref
            try:
                features, heavy_atoms = await _features_and_atoms_for(sdf)
                score = P.score_pose(model, features, heavy_atoms=heavy_atoms)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"{ref} could not be featurised, so it is shown unscored: {exc}")
                score = {}
            ligands.append(S.ligand_layer(
                ref, name, sdf, score,
                affinity_kcal_mol=(metadata or {}).get("affinity_kcal_mol"),
            ))

        scene = S.build_scene(
            model, receptor_text,
            receptor_format=_structure_format(self._storage, receptor_ref),
            receptor_ref=receptor_ref, model_ref=model_ref,
            label=(arguments.get("label") or "").strip() or f"Pharmacophore: {model_ref}",
            source=self.name, ligands=ligands,
        )
        lines = [
            f"Showing {model_ref}: {len(scene['features'])} feature(s) over "
            f"{receptor_ref}, with {len(scene['excluded_volumes'])} excluded volume(s)"
            + (
                f" ({scene['excluded_volumes_dropped']} more, further from the "
                "features, left out)."
                if scene["excluded_volumes_dropped"] else "."
            )
        ]
        for ligand in ligands:
            if not ligand["num_features"]:
                lines.append(f"  {ligand['label']}: shown, not scored.")
                continue
            lines.append(
                f"  {ligand['label']}: matches {ligand['num_matched']}/"
                f"{ligand['num_features']} feature(s), "
                f"{len(ligand['clashed_volumes'])} clash(es), "
                + ("passes." if ligand["passes"] else "does not pass.")
            )
        for warning in warnings:
            lines.append(f"Note: {warning}")
        return ToolResult.text(
            "\n".join(lines),
            metadata={"model_ref": model_ref, "receptor_ref": receptor_ref,
                      "warnings": warnings, "visualization_events": [scene]},
        )
