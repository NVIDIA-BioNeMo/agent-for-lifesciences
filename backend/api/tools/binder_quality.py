# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, sequence-anchored screening of stored binder predictions.

No inference or LLM-supplied scores. A pass is a computational triage outcome,
not evidence of binding affinity, stability, or experimental activity.
"""

import asyncio
import io
import json
import logging
from collections import Counter
from typing import Any

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.SeqUtils import seq1

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)
CRITERIA = {"minimum_of3_iptm": 0.65, "maximum_each_pose_rmsd_A": 2.0,
            "exact_sequences_required": True, "all_three_comparisons_required": True}
_FIELDS = {"id", "binder_sequence_ref", "design_ref", "openfold3_ref", "boltz2_ref"}
_STRUCTURE_TYPES = {"pdb", "mmcif", "cif", "annotated_cif"}
_FIELD_DEFINITIONS = {
    "sequence_match": "True when all three structures match the expected sequences, false on a verified mismatch, null while identity remains unverified.",
    "audit_complete": "True when every supplied candidate has all three verified structures, both scores and all three pose comparisons, including candidates that fail the quality gate.",
    "pending_boltz_ids": "Candidates needing a Boltz2 run under the selected screen mode. Repair any reported errors or missing inputs before declaring a full audit complete.",
    "short_contact_models": "Available models with interchain heavy-atom pairs below 2 Angstrom. Empty means no such pairs in the available models; it says nothing about hotspot coverage or energetic clashes.",
    "hotspot_contact_summary": "Per available model: checked hotspot count and target sequence indices with binder heavy-atom contact within 4.5 Angstrom. Null means no hotspot mapping was supplied, not absent contacts.",
}


def _sequence(content):
    sequence = "".join(content.decode("ascii").split()).upper()
    if not sequence or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Expected one nonempty canonical amino-acid sequence")
    return sequence


def _score(metadata, field):
    value = metadata.get(field)
    if value is None:
        return None
    if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Artifact {field} must be a finite numeric score in [0,1]")
    return float(value)


class UnverifiedPrediction(ValueError):
    """An independent predictor origin cannot be established."""


class StructureSequenceMismatch(ValueError):
    """Both chains were read, and their sequences do not match the expected pair."""


def _structure(content, target, binder, cif_required=False):
    text = content.decode("utf-8")
    is_cif = text.lstrip().startswith("data_")
    if cif_required and not is_cif:
        raise ValueError("Boltz requires its original mmCIF artifact")
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True, PERMISSIVE=False)
    models = list(parser.get_structure("complex", io.StringIO(text)))
    if len(models) != 1:
        raise ValueError("Expected exactly one coordinate model")
    chains = []
    for chain in models[0]:
        residues = [r for r in chain if r.id[0] == " "]
        if not residues:
            continue
        sequence = "".join(seq1(r.resname) for r in residues)
        if set(sequence) - set("ACDEFGHIKLMNPQRSTVWY") or any("CA" not in r for r in residues):
            raise ValueError("Noncanonical or missing-CA polymer residue")
        atoms = []
        for residue in residues:
            heavy = [a.coord for a in residue if a.element not in ("H", "D")
                     and (a.occupancy is None or a.occupancy > 0)]
            if not heavy:
                raise ValueError("Residue has no occupied heavy atoms")
            atoms.append(np.asarray(heavy, dtype=float))
        ca = np.asarray([r["CA"].coord for r in residues], dtype=float)
        if not np.isfinite(ca).all() or not np.isfinite(np.concatenate(atoms)).all():
            raise ValueError("Nonfinite coordinates")
        if any(r["CA"].occupancy is not None and r["CA"].occupancy <= 0 for r in residues):
            raise ValueError("Unoccupied CA atom")
        chains.append({"sequence": sequence, "chain": chain.id, "ca": ca, "atoms": atoms})
    targets = [c for c in chains if c["sequence"] == target]
    binders = [c for c in chains if c["sequence"] == binder]
    if target == binder or len(chains) != 2:
        raise ValueError("Missing or ambiguous target/binder chains; cannot verify both sequences")
    if len(targets) != 1 or len(binders) != 1:
        raise StructureSequenceMismatch("Mismatched exact target/binder sequences")
    return targets[0], binders[0]


def _fit(x, y):
    xc, yc = x.mean(axis=0), y.mean(axis=0)
    if min(np.linalg.matrix_rank(x-xc), np.linalg.matrix_rank(y-yc)) < 2:
        raise ValueError("Insufficient noncollinear CA coordinates for a stable fit")
    if np.array_equal(x, y):
        return np.eye(3), np.zeros(3)
    u, _, vt = np.linalg.svd((x-xc).T @ (y-yc))
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    return rotation, yc-xc @ rotation


def _rms(x, y):
    value = float(np.sqrt(np.mean(np.sum((x-y)**2, axis=1))))
    if not np.isfinite(value):
        raise ValueError("Nonfinite RMSD")
    return value


def _compare(moving, fixed):
    ta, ba = moving
    tb, bb = fixed
    rotation, shift = _fit(ta["ca"], tb["ca"])
    internal_rotation, internal_shift = _fit(ba["ca"], bb["ca"])
    return {"target_ca_rmsd_A": _rms(ta["ca"] @ rotation+shift, tb["ca"]),
            "binder_pose_ca_rmsd_A": _rms(ba["ca"] @ rotation+shift, bb["ca"]),
            "binder_internal_ca_rmsd_A": _rms(ba["ca"] @ internal_rotation+internal_shift, bb["ca"])}


def _flags(pair, hotspot_indices):
    target, binder = pair
    binder_atoms = np.concatenate(binder["atoms"])
    counts, minimum = 0, None
    for target_atoms in target["atoms"]:
        d2 = np.sum((target_atoms[:, None, :] - binder_atoms[None, :, :])**2, axis=2)
        counts += int(np.count_nonzero(d2 < 4.0))
        local_minimum = float(np.sqrt(d2.min()))
        minimum = local_minimum if minimum is None else min(minimum, local_minimum)
    contacts = []
    for index in hotspot_indices:
        atoms = target["atoms"][index-1]
        distance = float(np.sqrt(np.sum((atoms[:, None, :] - binder_atoms[None, :, :])**2, axis=2).min()))
        contacts.append({"target_sequence_index_1based": index, "residue": target["sequence"][index-1],
                         "minimum_heavy_atom_distance_A": distance, "contact_within_4_5_A": distance <= 4.5})
    return {"target_chain": target["chain"], "binder_chain": binder["chain"],
            "interchain_heavy_atom_pairs_below_2_A": counts, "short_contact_flag": counts > 0,
            "minimum_interchain_heavy_atom_distance_A": minimum, "hotspot_contacts": contacts}


def _score_table(candidates):
    """Rank non-error candidates using raw scores before the tool preview detail cutoff."""
    metrics = ("of3_iptm", "boltz_ranking")
    rows = [{key: candidate.get(key) for key in ("id", *metrics)} for candidate in candidates
            if candidate.get("status") != "error"]
    # Verified scores are finite and in [0, 1]; negative infinity places missing values last.
    rows.sort(key=lambda row: tuple(
        row[key] if row[key] is not None else float("-inf") for key in metrics
    ), reverse=True)
    best = {}
    for key in metrics:
        values = [row[key] for row in rows if row[key] is not None]
        top = max(values, default=None)
        best[key] = [row["id"] for row in rows if top is not None and row[key] == top]
    return {"score_table": rows, "best_score_ids": best}


class ScreenBinderCandidatesTool(BaseTool):
    @property
    def name(self):
        return "screen_binder_candidates"

    @property
    def tool_type(self):
        return ToolType.LOCAL

    @property
    def data_io_category(self):
        return DataIOCategory.BOTH

    @property
    def summary_template(self):
        return "Checking binder identities, confidence and complex-pose agreement..."

    def get_schema(self) -> dict[str, Any]:
        refs = {field: {"type": "string", "description": description} for field, description in {
            "id": "Unique candidate label.",
            "binder_sequence_ref": "Expected binder-only sequence reference.",
            "design_ref": "Design complex structure, or its convert_structure analysis copy.",
            "openfold3_ref": "Original OpenFold3 complex prediction; omit if not yet run.",
            "boltz2_ref": "Original Boltz2 complex mmCIF; omit during OF3-first triage.",
        }.items()}
        for field, data_type in (("binder_sequence_ref", "sequence"), ("design_ref", "pdb"),
                                 ("openfold3_ref", "pdb"), ("boltz2_ref", "mmcif")):
            refs[field]["x-aevom-reference"] = {"data_type": data_type}
        return {"type": "function", "function": {"name": self.name,
            "description": "Screen stored binder candidates by exact target/binder sequences and original predictor metadata; return JSON audit and score_table. Configurable gate defaults: OF3 ipTM >=0.65 and all three target-aligned binder C-alpha RMSDs <=2 Angstrom. Unverifiable inputs stay incomplete; contacts/distances are geometric flags. Triage sends survivors to Boltz2. For both predictors on every candidate, use full_audit, run pending_boltz_ids regardless of OF3 score, then rescreen.",
            "parameters": {"type": "object", "properties": {
                "minimum_of3_iptm": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.65},
                "maximum_each_pose_rmsd_A": {"type": "number", "minimum": 0, "default": 2.0},
                "screen_mode": {"type": "string", "enum": ["triage", "full_audit"], "default": "triage",
                                "description": "Use full_audit when both predictors are requested on every design."},
                "target_sequence_ref": {"type": "string", "description": "Expected observed target construct sequence; distinct from a full-length canonical sequence.", "x-aevom-reference": {"data_type": "sequence"}},
                "candidates": {"type": "array", "minItems": 1, "maxItems": 32, "items": {
                    "type": "object", "properties": refs, "required": ["id", "binder_sequence_ref", "design_ref"], "additionalProperties": False}},
                "hotspot_indices": {"type": "array", "items": {"type": "integer", "minimum": 1}, "uniqueItems": True,
                    "description": "Optional VERIFIED 1-based target SEQUENCE positions, never author residue numbers."},
            }, "required": ["target_sequence_ref", "candidates"], "additionalProperties": False}}}

    async def _input(self, ref, kinds, session_id):
        if not isinstance(ref, str) or not ref.strip() or self._storage.get_data_type(ref) not in kinds:
            raise ValueError("Expected a stored " + "/".join(sorted(kinds)) + " reference")
        content, metadata = await self._storage.retrieve_with_metadata(ref)
        metadata = metadata or {}
        return content, metadata

    async def _design(self, ref, session_id):
        content, meta = await self._input(ref, _STRUCTURE_TYPES, session_id)
        if meta.get("source") == "convert_structure":
            origin = meta.get("source_ref")
            if not origin or origin == ref:
                raise ValueError("Design analysis copy lacks an original source reference")
            original, meta = await self._input(origin, _STRUCTURE_TYPES, session_id)
            # Screen original design coordinates. A converted copy can omit atoms.
            content = original
        else:
            origin = ref
        return content, meta, origin

    async def _prediction_input(self, ref, label, session_id):
        content, meta = await self._input(ref, _STRUCTURE_TYPES, session_id)
        source = "openfold3" if label == "of3" else "boltz2"
        if meta.get("source") != source or meta.get("fallback_from"):
            raise UnverifiedPrediction(f"{label} artifact lacks original {source} provenance; run that predictor explicitly")
        score = _score(meta, "iptm_score" if label == "of3" else "confidence_score")
        return content, score

    async def _candidate(self, candidate, target, indices, session_id, screen_mode, criteria):
        row = {"id": candidate.get("id") if isinstance(candidate, dict) and isinstance(candidate.get("id"), str) else None,
               "status": "error", "complete": False, "needs_boltz": False, "reasons": [], "comparisons": {},
               "models": {}, "hotspot_contacts": {}, "sequence_match": None, "references": {}}
        try:
            if not isinstance(candidate, dict) or set(candidate) - _FIELDS:
                raise ValueError("Candidate must use only documented reference fields; caller scores are not accepted")
            if not isinstance(candidate.get("id"), str) or not candidate["id"].strip():
                raise ValueError("Candidate requires a nonempty string id")
            row["references"] = {k: v for k, v in candidate.items() if k.endswith("_ref") and isinstance(v, str)}
            sequence_content, sequence_meta = await self._input(candidate.get("binder_sequence_ref"), {"sequence"}, session_id)
            binder = _sequence(sequence_content)
            counts = dict(sorted(Counter(binder).items()))
            row.update({"target_length": len(target), "binder_length": len(binder), "composition": {
                "counts": counts, "unique_amino_acids": len(counts), "maximum_fraction": max(counts.values()) / len(binder)}})
            models = {}
            model_errors = False
            unverified = False
            for label, field in [("design", "design_ref"), ("of3", "openfold3_ref"), ("boltz", "boltz2_ref")]:
                ref = candidate.get(field)
                if not ref:
                    continue
                try:
                    if label == "design":
                        content, meta, original = await self._design(ref, session_id)
                        score = None
                    else:
                        content, score = await self._prediction_input(ref, label, session_id)
                        original = ref
                    model = await asyncio.to_thread(_structure, content, target, binder, label == "boltz")
                    flags = await asyncio.to_thread(_flags, model, indices)
                except Exception as exc:
                    # Retain independently valid models when one supplied result cannot be verified.
                    row["reasons"].append(str(exc))
                    if isinstance(exc, UnverifiedPrediction):
                        unverified = True
                    else:
                        model_errors = True
                    if isinstance(exc, StructureSequenceMismatch):
                        row["sequence_match"] = False
                    continue
                models[label] = model
                if score is not None:
                    row["of3_iptm" if label == "of3" else "boltz_ranking"] = score
                row["hotspot_contacts"][label] = flags.pop("hotspot_contacts")
                row["models"][label] = {"reference": original, **flags}
            if len(models) == 3:
                row["sequence_match"] = True
            for left, right in [("of3", "design"), ("boltz", "design"), ("of3", "boltz")]:
                if left in models and right in models:
                    row["comparisons"][left + "_vs_" + right] = await asyncio.to_thread(_compare, models[left], models[right])
            if row.get("of3_iptm", 1) < criteria["minimum_of3_iptm"]:
                row["reasons"].append("of3_iptm_below_" + f"{criteria['minimum_of3_iptm']:g}".replace(".", "_"))
            row["reasons"].extend(name + "_pose_above_" + f"{criteria['maximum_each_pose_rmsd_A']:g}".replace(".", "_") + "_A" for name, metric in row["comparisons"].items()
                                  if metric["binder_pose_ca_rmsd_A"] > criteria["maximum_each_pose_rmsd_A"])
            row["complete"] = row["sequence_match"] is True and len(row["comparisons"]) == 3 and "of3_iptm" in row and "boltz_ranking" in row
            if model_errors:
                row["status"] = "error"
            elif unverified:
                row["status"] = "incomplete"
            elif row["reasons"]:
                row["status"] = "fail"
            else:
                row["status"] = "pass" if row["complete"] else "incomplete"
            row["needs_boltz"] = bool(
                "design" in models and "of3" in models and "boltz" not in models
                and "of3_iptm" in row and not row["reasons"]
                and "of3_vs_design" in row["comparisons"]
            )
        except Exception as exc:
            row["status"] = "error"
            row["reasons"].append(str(exc))
        if screen_mode == "full_audit":
            row["needs_boltz"] = "design" in row["models"] and not row["references"].get("boltz2_ref")
        row["missing"] = [label for label in ("design", "of3", "boltz") if label not in row["models"]]
        row["missing"].extend(field for field in ("of3_iptm", "boltz_ranking") if field not in row)
        return row

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        if set(arguments) - {"target_sequence_ref", "candidates", "hotspot_indices", "screen_mode", "minimum_of3_iptm", "maximum_each_pose_rmsd_A"}:
            return ToolResult.invalid_arguments("Use only the documented arguments; caller scores cannot be supplied")
        criteria = dict(CRITERIA)
        for key in ("minimum_of3_iptm", "maximum_each_pose_rmsd_A"):
            value = arguments.get(key, criteria[key])
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0 or (key == "minimum_of3_iptm" and value > 1):
                return ToolResult.invalid_arguments(f"Invalid finite nonnegative screening criterion: {key}")
            criteria[key] = value
        screen_mode = arguments.get("screen_mode", "triage")
        if screen_mode not in ("triage", "full_audit"):
            return ToolResult.invalid_arguments("screen_mode must be triage or full_audit")
        candidates = arguments.get("candidates")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 32:
            return ToolResult.invalid_arguments("Provide between 1 and 32 candidates")
        scoped = getattr(self._storage, "session_id", None)
        session_id = self._session_id or scoped
        if self._storage is None or not session_id or (scoped and scoped != session_id):
            return ToolResult.error("Current session storage is required")
        try:
            content, meta = await self._input(arguments.get("target_sequence_ref"), {"sequence"}, session_id)
            target = _sequence(content)
            indices = arguments.get("hotspot_indices", [])
            if not isinstance(indices, list) or any(type(i) is not int or not 1 <= i <= len(target) for i in indices) or len(set(indices)) != len(indices):
                raise ValueError("Invalid verified target sequence hotspot indices")
        except Exception as exc:
            return ToolResult.error(f"Cannot load screen inputs: {exc}")
        report = {"schema_version": 3, "criteria": criteria, "target_sequence_ref": arguments["target_sequence_ref"],
                  "hotspot_indices": indices, "field_definitions": dict(_FIELD_DEFINITIONS), "candidates": [],
                  "limitations": "Computational triage only. Composition, hotspot proximity and <2A heavy-atom flags are separate from the gate; no affinity, stability or energetic clash validation."}
        seen = set()
        for candidate in candidates:
            row = await self._candidate(candidate, target, indices, session_id, screen_mode, criteria)
            if row["id"] is not None and row["id"] in seen:
                row["status"], row["complete"], row["needs_boltz"] = "error", False, False
                row["reasons"].append("Duplicate candidate id")
            if row["id"] is not None:
                seen.add(row["id"])
            report["candidates"].append(row)
        audit = {
            "screen_mode": screen_mode,
            "audit_complete": all(row["complete"] for row in report["candidates"]),
            "pending_boltz_ids": [row["id"] for row in report["candidates"] if row["needs_boltz"]],
        }
        report.update(audit)
        score_table = _score_table(report["candidates"])
        report.update(score_table)
        try:
            report_ref = await self._storage.store("json", json.dumps(report, allow_nan=False).encode(),
                {"session_id": session_id, "source": self.name, "target_sequence_ref": arguments["target_sequence_ref"]},
                description="Binder quality screen: exact sequences, OF3 confidence and three complex-pose comparisons")
        except Exception:
            logger.exception("Could not store binder quality report")
            return ToolResult.error("Could not store binder quality report")
        summaries = []
        for row in report["candidates"]:
            summary = {k: row[k] for k in ("id", "status", "complete", "needs_boltz", "reasons", "references", "sequence_match", "target_length", "binder_length", "of3_iptm", "boltz_ranking", "missing") if k in row}
            summary["pose_rmsd_A"] = {key: metric["binder_pose_ca_rmsd_A"] for key, metric in row["comparisons"].items()}
            summary["short_contact_models"] = [label for label, model in row["models"].items() if model["short_contact_flag"]]
            summary["hotspot_contact_summary"] = {
                label: {"checked": len(contacts), "contacting_target_indices": [
                    contact["target_sequence_index_1based"] for contact in contacts
                    if contact["contact_within_4_5_A"]]}
                for label, contacts in row["hotspot_contacts"].items()
            } if indices else None
            summaries.append(summary)
        return ToolResult.json_data({"report_ref": report_ref, **score_table,
            **audit, "criteria": criteria,
            "counts": dict(Counter(row["status"] for row in report["candidates"])), "candidates": summaries,
            "field_definitions": dict(_FIELD_DEFINITIONS), "limitations": report["limitations"]})
