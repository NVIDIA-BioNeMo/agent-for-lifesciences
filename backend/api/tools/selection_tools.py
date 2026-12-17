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

"""Tools that make, combine and show residue selections.

The agent's counterpart to a user picking residues in the viewer: both end in
the same ``selection`` artifact, so a selection made here can be shown to the
user, extended by them, and handed to a design tool without either side
knowing who made it.

Unlike ``structure_query`` these never wait on a browser. They compute from the
stored structure, so they work with the viewer closed, in an eval, and in
training; the viewer is only told to *show* the result.
"""

import asyncio
import hashlib
import json
import logging
from typing import Any, Optional

from api.selections.ops import (
    OPERATIONS,
    SelectionError,
    combine,
    expand,
    parse_residue_spec,
    select_residues,
)
from api.selections.residues import format_residue_listing, residues_from_atoms
from api.selections.service import store_built_selection
from api.selections.structure import parse_structure_atoms
from api.storage import ArtifactNotFoundError, InvalidReferenceError

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

# The viewer is sent every residue of a shown selection; this bounds the event.
MAX_SHOWN_RESIDUES = 2000


def _get_redis() -> Optional[Any]:
    """The shared Redis client, or None when this process has none.

    Imported lazily and tolerant of absence: the artifact is the selection, and
    Redis only makes it visible in the next turn's [SELECTION STATE].
    """
    try:
        from api.redis import get_redis

        return get_redis()
    except (RuntimeError, ImportError):
        return None


class _SelectionTool(BaseTool):
    """Shared plumbing for the selection tools."""

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return False

    async def _retrieve(self, reference: str, what: str) -> bytes:
        if self._storage is None:
            raise SelectionError(f"Storage service not available; cannot read the {what}.")
        try:
            return await self._storage.retrieve(reference)
        except InvalidReferenceError:
            raise SelectionError(f"Invalid {what} reference: '{reference}'.")
        except ArtifactNotFoundError:
            raise SelectionError(
                f"No {what} found for reference '{reference}'. It may have expired."
            )

    async def _load_selection(self, reference: str) -> dict[str, Any]:
        raw = await self._retrieve(reference, "selection")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            data = None
        if not isinstance(data, dict) or "atoms" not in data:
            raise SelectionError(
                f"'{reference}' is not a selection artifact. Pass a selection_* "
                "reference."
            )
        return data

    async def _load_structure(self, reference: str) -> list:
        raw = await self._retrieve(reference, "structure")
        atoms = parse_structure_atoms(raw.decode("utf-8", errors="replace"))
        if not atoms:
            raise SelectionError(
                f"Could not read any atoms from '{reference}'. Pass a PDB or "
                "mmCIF structure reference."
            )
        return atoms

    async def _store(
        self,
        atoms: list[dict[str, Any]],
        *,
        name: Optional[str],
        parent: Optional[str],
        summary: str,
        scope: str = "residue",
    ) -> dict[str, Any]:
        commit = getattr(self._storage, "commit", None)
        return await store_built_selection(
            atoms,
            storage=self._storage,
            redis_client=_get_redis(),
            session_id=self._session_id or "",
            provenance="agent",
            scope=scope,
            name=name,
            parent=parent,
            summary=summary,
            commit=commit,
        )


def _atom_address(residue: dict[str, Any]) -> Optional[tuple[str, str, int, str, str]]:
    """Return ``(numbering, chain, seq, ins_code, entity_type)`` for viewer addressing.

    Polymers use label ids (matching Mol*'s polymer PickSet). Non-polymers and
    waters have ``label_seq_id = 0`` in mmCIF and ``None`` in PDB parsing, so
    they are addressed by author ids (``auth_asym_id`` / ``auth_seq_id``) to
    avoid collapsing distinct waters onto ``(chain, 0)``.
    """
    entity_type = str(residue.get("entityType") or "polymer")
    label_chain = residue.get("chainId")
    label_seq = residue.get("seqNumber")
    if entity_type == "polymer" and label_chain is not None and isinstance(label_seq, int) and label_seq > 0:
        return ("label", str(label_chain), label_seq, "", entity_type)

    auth_chain = residue.get("authChainId") if residue.get("authChainId") is not None else label_chain
    auth_seq = residue.get("authSeqNumber") if residue.get("authSeqNumber") is not None else label_seq
    ins_code = str(residue.get("insCode") or "").strip()
    if auth_chain is None or auth_seq is None:
        return None
    if entity_type == "polymer":
        return ("label", str(auth_chain), int(auth_seq), "", entity_type)
    return ("auth", str(auth_chain), int(auth_seq), ins_code, entity_type)


def _entry_from_address(
    addr: tuple[str, str, int, str, str],
    atom_name: Optional[str] = None,
) -> dict[str, Any]:
    numbering, chain, seq, ins_code, entity_type = addr
    entry: dict[str, Any] = {"chain": chain, "seq": seq}
    if atom_name is not None:
        entry["name"] = atom_name
    if numbering == "auth":
        entry["numbering"] = "auth"
        if ins_code:
            entry["insCode"] = ins_code
        entry["entityType"] = entity_type
    return entry


def show_event(
    reference: str,
    atoms: list[dict[str, Any]],
    *,
    name: Optional[str],
    focus: bool = True,
    style: str = "highlight",
    colour: Optional[str] = None,
    pdb_ref: Optional[str] = None,
) -> dict[str, Any]:
    """The viewer event that displays a selection.

    Polymer residues travel as *label* ids; non-polymer and water residues
    travel with ``numbering="auth"`` (author chain + seq + optional insCode)
    so mmCIF waters do not collide on ``label_seq_id = 0``. Residues with only
    some of their atoms selected travel in ``atoms`` instead of ``residues``.
    """
    seen: set[tuple[str, str, int, str]] = set()
    residues: list[dict[str, Any]] = []
    addr_keys: list[tuple[str, str, int, str]] = []
    for atom in atoms:
        addr = _atom_address(atom.get("residue") or {})
        if addr is None:
            continue
        key = addr[:4]
        if key in seen:
            continue
        seen.add(key)
        addr_keys.append(key)
        residues.append(_entry_from_address(addr))

    # A residue with only some of its atoms selected is shown atom by atom, so
    # the viewer does not light up atoms nobody chose. Whole residues stay
    # residues, which is far fewer things to send and to select.
    partial_keys: set[tuple[str, str, int, str]] = set()
    for r in residues_from_atoms(atoms):
        if not r.partial:
            continue
        if r.entity_type == "polymer" and r.label_seq is not None and r.label_seq > 0:
            partial_keys.add(("label", r.label_chain, r.label_seq, ""))
        else:
            partial_keys.add(("auth", r.auth_chain, r.auth_seq, r.ins_code))

    shown_atoms: list[dict[str, Any]] = []
    if partial_keys:
        for atom in atoms:
            addr = _atom_address(atom.get("residue") or {})
            if addr is not None and addr[:4] in partial_keys and atom.get("name"):
                shown_atoms.append(_entry_from_address(addr, atom_name=atom["name"]))
        residues = [
            entry for entry, key in zip(residues, addr_keys) if key not in partial_keys
        ]

    event: dict[str, Any] = {
        "type": "show_selection",
        "selection_ref": reference,
        "name": name or "",
        "focus": focus,
        "style": style,
        "residues": residues[:MAX_SHOWN_RESIDUES],
    }
    if len(residues) > MAX_SHOWN_RESIDUES:
        event["truncated"] = len(residues)
    if shown_atoms:
        event["atoms"] = shown_atoms[:MAX_SHOWN_RESIDUES]
    if colour:
        event["colour"] = colour
    if pdb_ref:
        event["pdb_ref"] = pdb_ref
    return event


def _lineage_metadata(stored: dict[str, Any], parent: Optional[str]) -> dict[str, Any]:
    """Tool-result metadata the registry copies onto the tool's trace span.

    Provenance, size and parent are what let a trace answer "which selection
    did this design run use, who made it, and what was it derived from".
    """
    meta: dict[str, Any] = {
        "selection_ref": stored["reference"],
        "selection_provenance": "agent",
        "selection_atom_count": stored["atom_count"],
        "selection_residue_count": stored["residue_count"],
    }
    if parent:
        meta["selection_parent"] = parent
    return meta


def _summarise(kind: str, stored: dict[str, Any], name: Optional[str]) -> str:
    label = f" '{name}'" if name else ""
    return (
        f"{kind}{label}: {stored['atom_count']} atoms in {stored['residue_count']} "
        f"residues ({stored['residue_listing']}). Reference: {stored['reference']}. "
        f'Pass selection_ref="{stored["reference"]}" to python_execute, or use it as a '
        "hotspot selection for design."
    )


class SelectResiduesTool(_SelectionTool):
    """Select residues of a stored structure by number."""

    @property
    def name(self) -> str:
        return "select_residues"

    @property
    def summary_template(self) -> str:
        return "Selecting residues..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "select_residues",
                "description": (
                    "Select specific residues of a structure by chain and number, or use hotspot_proposal to propose a compact interface or surface patch on native mmCIF with exact sequence mapping. "
                    "without running a MolQL query. Creates the same kind of "
                    "selection_* reference as a selection the user picks in the "
                    "viewer, and shows it to them. Prefer this over structure_query "
                    "whenever you already know the residue numbers (an epitope you "
                    "were told, a hotspot list); use structure_query when the "
                    "residues are defined by geometry or chemistry.\n\n"
                    "Numbering: the default 'author' numbering is what the viewer "
                    "and the PDB entry display, and what a person means by 'residue "
                    "56'. Use 'label' only when you hold numbers from a design tool, "
                    "whose residue ids are label numbers. For some entries the two "
                    "differ by a constant offset."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "structure_ref": {
                            "type": "string",
                            "description": "PDB or mmCIF structure reference.",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "chain": {
                            "type": "string",
                            "description": "Chain id, in the same numbering system as 'numbering'.",
                        },
                        "hotspot_proposal": {
                            "type": "object", "additionalProperties": False,
                            "description": "Propose a compact geometric patch on a validated native mmCIF chain. Shows exact representative atoms for user confirmation; does not authorize generation. Omit residues/atoms/numbering at the top level.",
                            "properties": {
                                "sequence_ref": {"type": "string", "description": "Expected observed-chain sequence from this session.", "x-aevom-reference": {"data_type": "sequence"}},
                                "partner_chain": {"type": "string", "description": "Native protein partner author chain, if the requested interface is known."},
                                "count": {"type": "integer", "minimum": 1, "maximum": 4, "default": 3},
                                "candidates": {"type": "array", "minItems": 1, "maxItems": 500, "items": {
                                    "type": "object", "additionalProperties": False, "required": ["number", "amino_acid"],
                                    "properties": {"number": {"type": "integer"}, "insertion_code": {"type": "string"}, "amino_acid": {"type": "string"}}}},
                                "numbering": {"type": "string", "enum": ["author", "observed", "canonical"]},
                                "canonical_sequence_ref": {"type": "string", "x-aevom-reference": {"data_type": "sequence"}},
                                "evidence": {"type": "array", "maxItems": 12, "items": {
                                    "type": "object", "additionalProperties": False,
                                    "required": ["source_url", "accession", "taxon_id", "claim"], "properties": {
                                        "source_url": {"type": "string"}, "accession": {"type": "string"},
                                        "taxon_id": {"type": "integer"}, "claim": {"type": "string"}}}},
                            }, "required": ["sequence_ref"],
                        },
                        "residues": {
                            "type": "array",
                            "items": {"type": ["integer", "string"]},
                            "description": (
                                "Residue numbers and ranges, e.g. [56, \"100-120\", "
                                "\"52A\"]. A trailing letter is an insertion code. "
                                "Follow a residue with ':' and atom names to take only "
                                "those atoms of it: \"56:OH\", \"115:SD\", "
                                "\"123:CZ,OH\", \"100-110:sidechain\"."
                            ),
                        },
                        "numbering": {
                            "type": "string",
                            "enum": ["author", "label"],
                            "description": "Numbering system of chain and residues. Default 'author'.",
                        },
                        "atoms": {
                            "type": ["array", "string"],
                            "items": {"type": "string"},
                            "description": (
                                "Keep only these atoms of every residue listed, as names "
                                "(e.g. [\"CA\"]) or one keyword: 'backbone' (N, CA, C, O) "
                                "or 'sidechain'. A residue written 'N:atoms' uses its own "
                                "atoms instead. Omit for whole residues. Whole residues "
                                "send 8 to 14 atoms to a design; a hotspot is better at "
                                "about 5, so name the atoms that touch the binder."
                            ),
                        },
                        "name": {
                            "type": "string",
                            "description": "Short name shown with the selection, e.g. 'epitope'.",
                        },
                        "show": {
                            "type": "boolean",
                            "description": "Show and focus the selection in the viewer. Default true.",
                        },
                        "include_waters": {
                            "type": "boolean",
                            "description": (
                                "Allow selecting water (HOH) residues on mixed polymer+water chains. "
                                "Water-only chains (such as chain S) and 'HOH161'-prefixed specs "
                                "automatically include waters."
                            ),
                        },
                    },
                    "required": ["structure_ref", "chain"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        if arguments.get("hotspot_proposal") is not None:
            return await self._propose_hotspots(arguments)
        structure_ref = (arguments.get("structure_ref") or "").strip()
        chain = str(arguments.get("chain") or "").strip()
        items = arguments.get("residues")
        name = (arguments.get("name") or "").strip() or None
        if not structure_ref or not chain or not items:
            return ToolResult.invalid_arguments(
                "structure_ref, chain and residues are all required."
            )
        if isinstance(items, (int, str)):
            items = [items]
        try:
            spans = parse_residue_spec(items)
            structure = await self._load_structure(structure_ref)
            found = select_residues(
                structure,
                chain,
                spans,
                numbering=arguments.get("numbering") or "author",
                atom_names=arguments.get("atoms") or None,
                include_waters=bool(arguments.get("include_waters", False)),
            )
        except SelectionError as exc:
            return ToolResult.error(str(exc))

        if not found.atoms:
            return ToolResult.error(
                "None of those residues exist in chain "
                f"{chain}: {', '.join(found.missing)}. Nothing was selected."
            )

        payload = [a.to_payload() for a in found.atoms]
        stored = await self._store(
            payload,
            name=name,
            parent=None,
            summary=f"Residues {', '.join(str(s) for s in spans)} of chain {chain}",
            scope="atom" if found.atom_level else "residue",
        )
        text = _summarise("Selected", stored, name)
        if found.missing:
            text += f" Not found in chain {chain}: {', '.join(found.missing)}."

        metadata: dict[str, Any] = _lineage_metadata(stored, None)
        if arguments.get("show", True):
            metadata["visualization_events"] = [
                show_event(stored["reference"], payload, name=name, pdb_ref=structure_ref)
            ]
        return ToolResult.text(text, metadata=metadata)


    async def _propose_hotspots(self, arguments: dict[str, Any]) -> ToolResult:
        from .hotspot_geometry import map_epitope, propose_hotspots, validate_evidence
        from .structure_mapping import native_identity, observed_chain

        if any(arguments.get(key) is not None for key in ("residues", "atoms", "numbering", "include_waters")):
            return ToolResult.invalid_arguments("Use hotspot_proposal alone with an author chain; omit ordinary residue-selection options")
        options = arguments["hotspot_proposal"]
        allowed = {"sequence_ref", "partner_chain", "count", "candidates", "numbering", "canonical_sequence_ref", "evidence"}
        if not isinstance(options, dict) or set(options) - allowed:
            return ToolResult.invalid_arguments("Use only documented hotspot_proposal options")
        session = self._session_id or getattr(self._storage, "session_id", None)
        async def read(ref, kinds):
            if not session or not isinstance(ref, str) or self._storage.get_data_type(ref) not in kinds:
                raise ValueError("Expected a current-session sequence or native structure reference")
            content, meta = await self._storage.retrieve_with_metadata(ref)
            return content, meta or {}

        try:
            structure_ref = arguments.get("structure_ref")
            chain = arguments.get("chain")
            if not isinstance(chain, str) or not chain.strip():
                raise ValueError("Specify a nonempty author chain")
            native, _ = await read(structure_ref, {"mmcif", "cif", "annotated_cif", "pdb"})
            sequence, _ = await read(options.get("sequence_ref"), {"sequence"})
            canonical, canonical_meta = None, {}
            if options.get("canonical_sequence_ref"):
                canonical, canonical_meta = await read(options["canonical_sequence_ref"], {"sequence"})

            def compute():
                partner = options.get("partner_chain")
                if partner is not None and (not isinstance(partner, str) or not partner.strip()):
                    raise ValueError("partner_chain must be a nonempty author chain")
                info = observed_chain(native, chain, partner or "")
                if sequence.decode("ascii") != info["sequence"]:
                    raise ValueError("Expected sequence does not exactly match the observed native chain")
                identity = native_identity(native, info["target_label_chain"])
                evidence = validate_evidence(options.get("evidence", []), identity)
                explicit = options.get("candidates") is not None
                numbering = options.get("numbering")
                if (numbering or canonical is not None or evidence) and not explicit:
                    raise ValueError("Numbering, canonical mapping and evidence require explicit residue candidates")
                if numbering == "canonical":
                    if (canonical is None or canonical_meta.get("primary_accession") not in identity["uniprot_accessions"]
                            or str(canonical_meta.get("organism_id")) not in identity["taxon_ids"]):
                        raise ValueError("Canonical accession/species must match the native target entity")
                elif canonical is not None:
                    raise ValueError("canonical_sequence_ref requires canonical numbering")
                mapped = map_epitope(options["candidates"], numbering, info["residue_mapping"], info["sequence"],
                    canonical=canonical.decode("ascii") if canonical else None) if explicit else []
                epitope = [(r["auth_seq"], r["ins_code"]) for r in mapped] if explicit else None
                proposal = propose_hotspots(native.decode("utf-8"), chain, partner, epitope, count=options.get("count", 3))
                mapping = {(r["auth_seq"], r["ins_code"]): r for r in info["residue_mapping"]}
                atoms = parse_structure_atoms(native)
                payload = []
                for row in proposal["selected"]:
                    original = mapping[(row["author_residue"], row["insertion_code"])]
                    row["sequence_index"] = original["sequence_index"]
                    matches = [a for a in atoms if a.residue_key == (chain, row["author_residue"], row["insertion_code"])
                        and a.label_chain == original["label_chain"] and a.label_seq == original["label_seq"]
                        and a.comp_id == row["residue"] and a.name == row["representative_atom"]]
                    if len(matches) != 1:
                        raise ValueError("Representative atom does not resolve exactly once in the native structure")
                    payload.append(matches[0].to_payload())
                report = {"source_ref": structure_ref, "sequence_ref": options["sequence_ref"],
                    "sha256": hashlib.sha256(native).hexdigest(), "native_identity": identity,
                    "mapped_epitope": mapped, "canonical_sequence_ref": options.get("canonical_sequence_ref"),
                    "numbering": numbering, "evidence": evidence, "evidence_claims_independently_verified": False,
                    "proposal": proposal, "hotspot_indices": [r["sequence_index"] for r in proposal["selected"]],
                    "limitations": info["warnings"] + ["Protein-only geometry ignores glycans, membranes, missing side chains and alternate conformations. A proposal is not a validated energetic hotspot or evidence of binding."]}
                return report, payload

            report, payload = await asyncio.to_thread(compute)
            name = arguments.get("name") or "Proposed geometric hotspot atoms"
            stored = await self._store(payload, name=name, parent=None, scope="atom",
                summary="One native representative side-chain atom per proposed residue; requires user confirmation")
            report["selection_ref"] = stored["reference"]
            report_ref = await self._storage.store("json", json.dumps(report).encode(),
                {"source": self.name, "source_ref": structure_ref, "session_id": session}, description="Geometric hotspot proposal and exact numbering provenance")
            result = ToolResult.json_data({"selection_ref": stored["reference"], "report_ref": report_ref,
                "hotspot_indices": report["hotspot_indices"], "selected": report["proposal"]["selected"],
                "mode": report["proposal"]["mode"], "hypothesis": True, "requires_confirmation": True,
                "warnings": report["limitations"]})
            result.metadata = _lineage_metadata(stored, None)
            if arguments.get("show", True):
                result.metadata["visualization_events"] = [show_event(stored["reference"], payload, name=name, pdb_ref=structure_ref)]
            return result
        except Exception as exc:
            return ToolResult.error(f"Cannot propose hotspot selection: {exc}")


class CombineSelectionsTool(_SelectionTool):
    """Union, intersect, subtract or grow selections."""

    @property
    def name(self) -> str:
        return "combine_selections"

    @property
    def summary_template(self) -> str:
        return "Combining selections..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "combine_selections",
                "description": (
                    "Make a new selection from existing selection_* references; the "
                    "inputs are left unchanged and the result records the first as "
                    "its parent. It combines a user's hand-picked residues or "
                    "atoms with your own just as well as two of yours. When "
                    "either input holds chosen atoms rather than whole residues "
                    "it compares atoms, so subtracting one atom leaves the rest "
                    "of its residue; otherwise it compares residues.\n\n"
                    "- union: everything in either selection\n"
                    "- intersect: what is in both selections\n"
                    "- subtract: what is in the first and not in the second\n"
                    "- expand: the first plus every residue within 'radius' angstroms "
                    "of it (needs structure_ref)"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "operation": {"type": "string", "enum": list(OPERATIONS)},
                        "selection_ref": {
                            "type": "string",
                            "description": "The first selection.",
                            "x-aevom-reference": {"data_type": "selection"},
                        },
                        "other_selection_ref": {
                            "type": "string",
                            "description": "The second selection (union, intersect, subtract).",
                            "x-aevom-reference": {"data_type": "selection"},
                        },
                        "structure_ref": {
                            "type": "string",
                            "description": "Structure to measure in (expand).",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "radius": {
                            "type": "number",
                            "description": "Angstroms, for expand (0-30).",
                        },
                        "name": {"type": "string", "description": "Short name for the result."},
                        "show": {
                            "type": "boolean",
                            "description": "Show and focus the result in the viewer. Default true.",
                        },
                    },
                    "required": ["operation", "selection_ref"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        operation = (arguments.get("operation") or "").strip()
        first_ref = (arguments.get("selection_ref") or "").strip()
        second_ref = (arguments.get("other_selection_ref") or "").strip()
        structure_ref = (arguments.get("structure_ref") or "").strip()
        name = (arguments.get("name") or "").strip() or None

        if operation not in OPERATIONS:
            return ToolResult.invalid_arguments(
                f"operation must be one of: {', '.join(OPERATIONS)}."
            )
        if not first_ref:
            return ToolResult.invalid_arguments("selection_ref is required.")

        try:
            first = await self._load_selection(first_ref)
            atoms = [a for a in first.get("atoms", [])]
            scope = "atom" if first.get("scope", "atom") == "atom" else "residue"
            if operation == "expand":
                if not structure_ref or arguments.get("radius") is None:
                    return ToolResult.invalid_arguments(
                        "expand needs structure_ref and radius."
                    )
                structure = await self._load_structure(structure_ref)
                try:
                    radius = float(arguments["radius"])
                except (TypeError, ValueError):
                    return ToolResult.invalid_arguments("radius must be a number.")
                result = expand(atoms, structure, radius)
                summary = f"{radius:g} A shell around {first_ref}"
            else:
                if not second_ref:
                    return ToolResult.invalid_arguments(
                        f"{operation} needs other_selection_ref."
                    )
                second = await self._load_selection(second_ref)
                atom_level = scope == "atom" or second.get("scope", "atom") == "atom"
                result = combine(
                    operation, atoms, second.get("atoms", []), atom_level=atom_level
                )
                scope = "atom" if atom_level else "residue"
                summary = f"{first_ref} {operation} {second_ref}"
        except SelectionError as exc:
            return ToolResult.error(str(exc))

        if not result:
            return ToolResult.error(
                "The result is empty, so no selection was created. "
                f"({operation} left no residues.)"
            )

        stored = await self._store(
            result, name=name, parent=first_ref, summary=summary, scope=scope
        )
        metadata: dict[str, Any] = _lineage_metadata(stored, first_ref)
        if arguments.get("show", True):
            metadata["visualization_events"] = [
                show_event(stored["reference"], result, name=name, pdb_ref=structure_ref or None)
            ]
        return ToolResult.text(_summarise(operation.capitalize(), stored, name), metadata=metadata)


class ShowSelectionTool(_SelectionTool):
    """Show an existing selection in the viewer."""

    @property
    def name(self) -> str:
        return "show_selection"

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.INPUT_RETRIEVES

    @property
    def summary_template(self) -> str:
        return "Showing selection..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "show_selection",
                "description": (
                    "Show an existing selection_* reference in the 3D viewer: select "
                    "its residues and optionally focus the camera. Works for "
                    "selections the user made and ones you made. Use it to point at "
                    "what you are about to analyse or design against."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "selection_ref": {
                            "type": "string",
                            "x-aevom-reference": {"data_type": "selection"},
                        },
                        "focus": {
                            "type": "boolean",
                            "description": "Move the camera to the selection. Default true.",
                        },
                        "colour": {
                            "type": "string",
                            "description": "Optional highlight colour as #RRGGBB.",
                        },
                    },
                    "required": ["selection_ref"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        reference = (arguments.get("selection_ref") or "").strip()
        if not reference:
            return ToolResult.invalid_arguments("selection_ref is required.")
        colour = (arguments.get("colour") or "").strip() or None
        if colour and not (len(colour) == 7 and colour.startswith("#")):
            return ToolResult.invalid_arguments("colour must look like #RRGGBB.")
        try:
            data = await self._load_selection(reference)
        except SelectionError as exc:
            return ToolResult.error(str(exc))
        atoms = data.get("atoms", [])
        residues = residues_from_atoms(atoms)
        if not residues:
            return ToolResult.error(f"'{reference}' contains no residues to show.")
        event = show_event(
            reference,
            atoms,
            name=data.get("name"),
            focus=bool(arguments.get("focus", True)),
            colour=colour,
        )
        return ToolResult.text(
            f"Showing {reference} in the viewer: {len(residues)} residues "
            f"({format_residue_listing(residues)}).",
            metadata={"visualization_events": [event]},
        )
