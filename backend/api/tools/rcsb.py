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

"""RCSB PDB API tools for retrieving protein structures.

This module provides two tools for the AI agent to retrieve and prepare
protein structures from RCSB PDB:

1. search_rcsb - A proxy over the RCSB Search API that passes the agent's
   query through verbatim and enriches the hits with per-entry facts
2. fetch_and_clean_pdb - Download biological assembly and remove water molecules

The two-tool design allows the agent to reason about which structure to use
based on method, resolution, ligand presence (apo vs holo), and other factors.

The search tool applies no filters of its own. It used to hard-code
"X-RAY DIFFRACTION", resolution <= 3.0 A and organism "Homo sapiens", which
made whole classes of target invisible: TRPV1 has 84 entries in the PDB, 80 of
them cryo-EM, and those filters left 2. Deciding what counts as a usable
structure is the agent's job, so the filters are now the agent's to write --
and the injected experimental-method facet is what tells it what a narrow
filter is costing.
"""

import asyncio
import hashlib
import copy
from dataclasses import dataclass
import gzip
import io
import json
import logging
import re
import string
import time
from typing import Any, Literal

import httpx
import numpy as np
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select
from Bio.PDB.Atom import DisorderedAtom
from Bio.PDB.Model import Model
from Bio.PDB.PDBExceptions import PDBIOException
from Bio.PDB.Structure import Structure

from api.storage import format_storage_message

from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

# RCSB endpoints. The Search API returns identifiers only; every descriptive
# field (title, method, resolution, ligands) comes from the Data API.
SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA_GRAPHQL_URL = "https://data.rcsb.org/graphql"
SEARCH_SCHEMA_URL = "https://search.rcsb.org/rcsbsearch/v2/metadata/schema"

HTTP_TIMEOUT = 30.0

# Hits returned to the model per call. RCSB itself defaults to 10 and allows
# 10,000; the ceiling here is a context budget, not an API limit. `paginate.start`
# is passed through untouched so the agent can page past it.
DEFAULT_ROWS = 10
MAX_ROWS = 25

# Enrichment is only meaningful for identifiers that name a whole entry.
ENTRY_RETURN_TYPE = "entry"

RETURN_TYPES = (
    "entry",
    "assembly",
    "polymer_entity",
    "non_polymer_entity",
    "polymer_instance",
    "mol_definition",
)

METHOD_FACET_NAME = "experimental_method"
METHOD_FACET_ATTRIBUTE = "rcsb_entry_info.experimental_method"

# Legacy 4-character codes, the extended `pdb_0000xxxx` form, and computed
# structure model IDs (`AF_...`, `MA_...`), which the Data API also resolves.
# Anything else is not an entry identifier and is not worth a lookup.
_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9_]{4,32}$")

# Fields pulled for each hit. Kept deliberately small: this text goes into the
# model's context, and a wide selection would crowd out the hits themselves.
_ENTRY_FACTS_QUERY = """query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    struct { title }
    rcsb_entry_info {
      resolution_combined
      experimental_method
      structure_determination_methodology
    }
    rcsb_accession_info { initial_release_date }
    nonpolymer_entities {
      nonpolymer_comp { chem_comp { id name formula_weight } }
    }
    rcsb_binding_affinity { comp_id type value unit }
  }
}"""

_ENTRY_TITLE_QUERY = """query($ids: [String!]!) {
  entries(entry_ids: $ids) { rcsb_id struct { title } rcsb_entry_info { resolution_combined } }
}"""

# Per-hit truncation limits. These bound the worst case rather than the typical
# one: a ligand's `id` is the actionable handle, and its name only has to be
# recognizable enough to tell a drug-like molecule from a lipid or detergent.
_MAX_TITLE_CHARS = 80
_MAX_LIGAND_NAME_CHARS = 36
_MAX_LIGANDS_PER_ENTRY = 4
_MAX_AFFINITIES_PER_ENTRY = 2

# A full page of ligand-rich entries exceeds the 2,000-token default, and
# truncating it is worse than it sounds: the budget keeps the head and tail of
# the text, so a list of candidates loses its middle — silently, and precisely
# where the agent is choosing from. The caps above keep the worst case under
# this ceiling; test_a_full_page_fits_the_response_budget pins that down.
#
# The ceiling is only approached when the agent asks for all 25 rows and every
# hit is ligand-dense. A default page of 10 real hits costs about 1,200 tokens.
_MAX_RESPONSE_TOKENS = 5000


def _as_json_lines(records: list[dict[str, Any]]) -> str:
    """Render one compact JSON object per line.

    Indented JSON costs about a third more tokens for the same content, which
    is the difference between a full page of hits fitting the budget and not.
    """
    return "\n".join(json.dumps(record, separators=(",", ":")) for record in records)

# Common ions, buffers, and crystallization additives to exclude from "drug-like" ligands
# These are frequently present but not relevant for docking candidate selection
COMMON_NON_DRUG_LIGANDS = {
    # Ions
    'CA', 'MG', 'ZN', 'FE', 'MN', 'CU', 'NA', 'K', 'CL', 'BR', 'I',
    'NI', 'CO', 'CD', 'HG', 'PB', 'SR', 'BA', 'LI', 'CS', 'FE2', 'FE3',
    # Common buffers/additives
    'SO4', 'PO4', 'GOL', 'EDO', 'PEG', 'ACT', 'DMS', 'MPD',
    'TRS', 'MES', 'EPE', 'BME', 'CIT', 'IPA', 'ACE', 'FMT',
    'SCN', 'NO3', 'IOD', 'AZI',
    # Crystallization additives and PEG variants
    'PGE', 'PG4', 'PE4', 'P6G', '1PE', '2PE', 'PG0', 'PE8',
    # Water and common solvents
    'HOH', 'DOD', 'EOH', 'MOH',
}


# Metal ions that may be catalytically important and should optionally be kept
CATALYTIC_METAL_IONS = {
    'ZN', 'MG', 'CA', 'FE', 'MN', 'CU', 'NI', 'CO', 'FE2', 'FE3'
}

# Water molecules to always remove
WATER_RESIDUES = {'HOH', 'DOD'}


class RcsbSearchError(Exception):
    """An RCSB response the agent can act on.

    RCSB's own 4xx messages name the offending attribute or operator, so they
    are relayed verbatim rather than replaced with wording of our own.
    """


def _clamp_rows(value: Any) -> int:
    """Bound the page size, treating a non-positive request as unspecified.

    RCSB reads rows=0 as "facets only", but a model that emits it almost always
    meant "some rows"; return_counts covers the deliberate case.
    """
    try:
        rows = int(value)
    except (TypeError, ValueError):
        return DEFAULT_ROWS
    if rows < 1:
        return DEFAULT_ROWS
    return min(rows, MAX_ROWS)


def _clamp_start(value: Any) -> int:
    """Bound the page offset. RCSB rejects start + rows beyond 10,000."""
    try:
        start = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, min(start, 10_000 - MAX_ROWS))


def _apply_request_guards(request_options: Any) -> dict[str, Any]:
    """Bound a model-supplied `request_options` to what fits in context.

    Everything not named here passes through, so `sort`, `group_by` and
    `results_content_type` reach RCSB exactly as written.
    """
    options = copy.deepcopy(request_options) if isinstance(request_options, dict) else {}

    # `return_all_hits` ignores `paginate` and can return 10,000 identifiers.
    options.pop("return_all_hits", None)

    counts_only = bool(options.get("return_counts"))

    if not counts_only:
        paginate = options.get("paginate")
        paginate = dict(paginate) if isinstance(paginate, dict) else {}
        paginate["rows"] = _clamp_rows(paginate.get("rows"))
        paginate["start"] = _clamp_start(paginate.get("start"))
        options["paginate"] = paginate

        # Grouped results carry their members inside `group_set`, which the
        # compact verbosity flattens away. Only force compact when the response
        # is a plain list of identifiers.
        if options.get("group_by_return_type") != "groups":
            options["results_verbosity"] = "compact"

        # The method breakdown of the *whole* match set, not just this page. An
        # agent that filters to X-ray sees here how many cryo-EM entries that
        # cost it. Skipped when the agent asked for facets of its own, and
        # pointless alongside return_counts, which suppresses facets.
        if not options.get("facets"):
            options["facets"] = [
                {
                    "name": METHOD_FACET_NAME,
                    "aggregation_type": "terms",
                    "attribute": METHOD_FACET_ATTRIBUTE,
                }
            ]

    return options


async def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, Any]:
    """POST JSON and return the status with the decoded body (None if empty)."""
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        response = await client.post(
            url, json=payload, headers={"Content-Type": "application/json"}
        )

    body: Any = None
    if response.content:
        try:
            body = response.json()
        except ValueError:
            body = None
    return response.status_code, body


async def _run_search(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Execute a Search API query.

    Returns None for HTTP 204, which RCSB uses for "processed, no hits" -- an
    outcome, not a failure.
    """
    try:
        status, body = await _post_json(SEARCH_URL, payload)
    except httpx.HTTPError as exc:
        raise RcsbSearchError(f"Could not reach the RCSB Search API: {exc}") from exc

    if status == 204:
        return None

    if status >= 400:
        detail = ""
        if isinstance(body, dict):
            detail = str(body.get("message") or "").strip()
        raise RcsbSearchError(
            f"RCSB Search API rejected the query (HTTP {status})"
            + (f": {detail}" if detail else ".")
        )

    if not isinstance(body, dict):
        raise RcsbSearchError("RCSB Search API returned a response that was not JSON.")

    return body


async def _graphql(query: str, ids: list[str]) -> list[dict[str, Any]]:
    """Run a Data API GraphQL query over a batch of entry IDs."""
    status, body = await _post_json(DATA_GRAPHQL_URL, {"query": query, "variables": {"ids": ids}})

    if status >= 400 or not isinstance(body, dict):
        raise RcsbSearchError(f"RCSB Data API returned HTTP {status}.")

    errors = body.get("errors")
    if errors:
        first = errors[0].get("message") if isinstance(errors[0], dict) else str(errors[0])
        raise RcsbSearchError(f"RCSB Data API error: {first}")

    entries = (body.get("data") or {}).get("entries") or []
    return [entry for entry in entries if isinstance(entry, dict)]


_CCD_SMILES_QUERY = (
    "query($id: String!) { chem_comp(comp_id: $id) { "
    "rcsb_chem_comp_descriptor { SMILES SMILES_stereo } } }"
)
_ccd_smiles_cache: dict[str, str] = {}


async def ccd_smiles(code: str) -> str:
    """The SMILES of a PDB chemical component (the stereo form when there is one), e.g. for bond orders.

    Raises RcsbSearchError for an unknown code or an unreachable Data API.
    """
    code = code.strip().upper()
    if code in _ccd_smiles_cache:
        return _ccd_smiles_cache[code]
    try:
        status, body = await _post_json(DATA_GRAPHQL_URL, {"query": _CCD_SMILES_QUERY, "variables": {"id": code}})
    except httpx.HTTPError as exc:
        raise RcsbSearchError(f"Could not reach the RCSB Data API: {exc}") from exc
    if status >= 400 or not isinstance(body, dict):
        raise RcsbSearchError(f"RCSB Data API returned HTTP {status}.")
    component = (body.get("data") or {}).get("chem_comp") or {}
    descriptor = component.get("rcsb_chem_comp_descriptor") or {}
    smiles = descriptor.get("SMILES_stereo") or descriptor.get("SMILES")
    if not smiles:
        raise RcsbSearchError(f"No chemical component '{code}' with a SMILES in the PDB's dictionary.")
    _ccd_smiles_cache[code] = smiles
    return smiles


def _first_resolution(entry_info: dict[str, Any]) -> float | None:
    """Return the entry's resolution, or None when it has none.

    NMR entries have no resolution at all. That is a fact about the entry, not
    a reason to drop it, so None is reported as None.
    """
    values = entry_info.get("resolution_combined") or []
    if not isinstance(values, list) or not values:
        return None
    try:
        return round(float(values[0]), 2)
    except (TypeError, ValueError):
        return None


def _drug_like_ligands(nonpolymer_entities: Any) -> list[dict[str, Any]]:
    """Extract ligands worth docking against, dropping ions and buffers."""
    ligands: list[dict[str, Any]] = []
    for npe in nonpolymer_entities or []:
        if not isinstance(npe, dict):
            continue
        chem_comp = ((npe.get("nonpolymer_comp") or {}).get("chem_comp")) or {}
        lig_id = (chem_comp.get("id") or "").strip()
        if not lig_id or lig_id.upper() in COMMON_NON_DRUG_LIGANDS:
            continue
        ligand: dict[str, Any] = {"id": lig_id, "name": (chem_comp.get("name") or "")[:_MAX_LIGAND_NAME_CHARS]}
        weight = chem_comp.get("formula_weight")
        if isinstance(weight, (int, float)):
            ligand["formula_weight"] = round(float(weight), 1)
        ligands.append(ligand)
        if len(ligands) >= _MAX_LIGANDS_PER_ENTRY:
            break
    return ligands


def _binding_affinities(raw: Any) -> list[dict[str, Any]]:
    """Summarize BindingDB measurements attached to the entry, if any."""
    affinities: list[dict[str, Any]] = []
    for item in raw or []:
        if not isinstance(item, dict) or item.get("value") is None:
            continue
        affinities.append(
            {
                "comp_id": item.get("comp_id"),
                "type": item.get("type"),
                "value": item.get("value"),
                "unit": item.get("unit"),
            }
        )
        if len(affinities) >= _MAX_AFFINITIES_PER_ENTRY:
            break
    return affinities


def _entry_facts(entry: dict[str, Any]) -> dict[str, Any]:
    """Flatten one Data API entry into the record the model sees."""
    entry_info = entry.get("rcsb_entry_info") or {}
    ligands = _drug_like_ligands(entry.get("nonpolymer_entities"))
    release = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")

    facts: dict[str, Any] = {
        "pdb_id": entry.get("rcsb_id", ""),
        "title": ((entry.get("struct") or {}).get("title") or "")[:_MAX_TITLE_CHARS],
        "experimental_method": entry_info.get("experimental_method"),
        "resolution": _first_resolution(entry_info),
        "released": release[:10],
        "is_holo": bool(ligands),
        "ligands": ligands,
    }

    methodology = entry_info.get("structure_determination_methodology")
    if methodology and methodology != "experimental":
        facts["methodology"] = methodology

    affinities = _binding_affinities(entry.get("rcsb_binding_affinity"))
    if affinities:
        facts["binding_affinity"] = affinities

    return facts


async def _enrich_entries(pdb_ids: list[str]) -> list[dict[str, Any]]:
    """Attach per-entry facts to search hits, preserving the search order.

    The Data API answers in its own order, so results are re-keyed by ID. An
    entry the Data API does not know about still appears, as a bare ID.
    """
    queryable = [pdb_id for pdb_id in pdb_ids if _ENTRY_ID_RE.match(pdb_id)]
    if not queryable:
        return [{"pdb_id": pdb_id} for pdb_id in pdb_ids]

    entries = await _graphql(_ENTRY_FACTS_QUERY, queryable)
    by_id = {}
    for entry in entries:
        rcsb_id = entry.get("rcsb_id")
        if rcsb_id:
            by_id[str(rcsb_id).upper()] = _entry_facts(entry)

    return [by_id.get(pdb_id.upper(), {"pdb_id": pdb_id}) for pdb_id in pdb_ids]


def _result_identifiers(result_set: Any) -> list[str]:
    """Pull identifiers from a result set of either verbosity shape."""
    identifiers: list[str] = []
    for hit in result_set or []:
        if isinstance(hit, str):
            identifiers.append(hit)
        elif isinstance(hit, dict) and hit.get("identifier"):
            identifiers.append(str(hit["identifier"]))
    return identifiers


def _format_facets(facets: Any) -> str:
    """Render facet buckets as one line per facet."""
    lines: list[str] = []
    for facet in facets or []:
        if not isinstance(facet, dict):
            continue
        buckets = [b for b in (facet.get("buckets") or []) if isinstance(b, dict)]
        if not buckets:
            continue
        rendered = ", ".join(
            f"{bucket.get('label')}: {bucket.get('population')}" for bucket in buckets[:12]
        )
        lines.append(f"{facet.get('name', 'facet')} — {rendered}")
    return "\n".join(lines)


# Flattened search schema, populated on first use. The schema is ~1.4 MB and
# describes ~1900 attributes, so it is fetched lazily rather than at import:
# blocking application startup on a network call is the problem the previous
# rcsbapi-based implementation had to work around.
_ATTRIBUTE_INDEX: list[dict[str, Any]] | None = None
_ATTRIBUTE_INDEX_RETRY_AFTER = 0.0
_ATTRIBUTE_INDEX_RETRY_SECONDS = 300.0
_SCHEMA_TIMEOUT = 10.0
_SCALAR_TYPES = {"string", "number", "integer", "boolean", "date"}
_MAX_ATTRIBUTE_MATCHES = 25


def _flatten_schema(node: Any, path: str = "") -> list[dict[str, Any]]:
    """Walk the search schema into a flat list of dotted attribute paths.

    Arrays are transparent: an attribute inside an array of objects is
    addressed by the same dotted path as a plain nested object would be.
    """
    if not isinstance(node, dict):
        return []

    found: list[dict[str, Any]] = []

    properties = node.get("properties")
    if isinstance(properties, dict):
        for key, value in properties.items():
            found.extend(_flatten_schema(value, f"{path}.{key}" if path else key))

    if node.get("type") == "array" and isinstance(node.get("items"), dict):
        found.extend(_flatten_schema(node["items"], path))

    if path and node.get("type") in _SCALAR_TYPES:
        entry: dict[str, Any] = {"attribute": path, "type": node["type"]}
        description = node.get("description")
        if isinstance(description, str) and description.strip():
            entry["description"] = " ".join(description.split())[:160]
        enum = node.get("enum")
        if isinstance(enum, list) and enum:
            entry["allowed_values"] = [str(value) for value in enum[:20]]
        found.append(entry)

    return found


async def _attribute_index() -> list[dict[str, Any]] | None:
    """Return the flattened attribute index, or None if it cannot be fetched.

    Discovery is a convenience on top of a tool that works without it, so a
    failure degrades to None instead of failing the call. Failures are cached
    briefly so a network outage does not add a timeout to every request.
    """
    global _ATTRIBUTE_INDEX, _ATTRIBUTE_INDEX_RETRY_AFTER

    if _ATTRIBUTE_INDEX is not None:
        return _ATTRIBUTE_INDEX

    if time.monotonic() < _ATTRIBUTE_INDEX_RETRY_AFTER:
        return None

    try:
        async with httpx.AsyncClient(timeout=_SCHEMA_TIMEOUT) as client:
            response = await client.get(SEARCH_SCHEMA_URL)
        response.raise_for_status()
        schema = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Could not fetch the RCSB search schema: %s", exc)
        _ATTRIBUTE_INDEX_RETRY_AFTER = time.monotonic() + _ATTRIBUTE_INDEX_RETRY_SECONDS
        return None

    _ATTRIBUTE_INDEX = _flatten_schema(schema)
    logger.info("Indexed %d RCSB search attributes", len(_ATTRIBUTE_INDEX))
    return _ATTRIBUTE_INDEX


def _match_attributes(index: list[dict[str, Any]], needle: str) -> list[dict[str, Any]]:
    """Rank attributes matching `needle` in their path, then their description."""
    lowered = needle.lower()
    by_path = [item for item in index if lowered in item["attribute"].lower()]
    by_description = [
        item
        for item in index
        if lowered not in item["attribute"].lower()
        and lowered in item.get("description", "").lower()
    ]
    return (by_path + by_description)[:_MAX_ATTRIBUTE_MATCHES]


def _first_query_value(node: Any, depth: int = 0) -> str | None:
    """Find the first human-recognizable value in a query tree, for the UI."""
    if depth > 6 or not isinstance(node, dict):
        return None

    value = (node.get("parameters") or {}).get("value")
    if isinstance(value, str) and value.strip():
        return value.strip()[:40]
    if isinstance(value, (int, float)):
        return None

    for child in node.get("nodes") or []:
        found = _first_query_value(child, depth + 1)
        if found:
            return found
    return None


def remove_alternate_conformations(structure):
    """Remove non-primary alternate conformations using Biopython's native tools.
    
    Many PDB structures contain alternate conformations (altloc A, B, etc.) where
    crystallographers have modeled multiple positions for flexible atoms. When
    visualizing or analyzing structures, this can appear as "duplicate" atoms.
    
    This function uses Biopython's DisorderedAtom.disordered_remove() to keep only
    the currently selected conformation (by default, the one with highest occupancy)
    and removes all others. It also clears the altloc indicator so the output is clean.
    
    Args:
        structure: A Biopython Structure object (modified in place)
        
    Returns:
        int: Number of alternate conformations removed
    """
    removed_count = 0
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue.get_list():
                    if isinstance(atom, DisorderedAtom) and atom.is_disordered():
                        altlocs = list(atom.disordered_get_id_list())
                        if len(altlocs) > 1:
                            selected = atom.get_altloc()
                            # Remove all non-selected alternate conformations
                            for altloc in altlocs:
                                if altloc != selected:
                                    atom.disordered_remove(altloc)
                                    removed_count += 1
                            # Clear the altloc indicator on the remaining atom
                            atom.selected_child.altloc = ' '
    return removed_count


class CleanForDockingSelect(Select):
    """Biopython Select class that cleans PDB structures for docking or visualization.
    
    Always removes:
    - Water molecules (HOH, DOD) - interfere with docking calculations
    - Crystallization additives and buffers (GOL, EDO, PEG, etc.)
    
    Optionally removes (controlled by keep_ligands):
    - Drug-like ligands - removed for docking, kept for visualization/reference
    
    Optionally keeps (controlled by keep_metals):
    - Catalytically important metal ions (ZN, MG, etc.)
    
    Note: Alternate conformations are handled separately by remove_alternate_conformations()
    which should be called on the structure before saving.
    """
    
    def __init__(self, keep_metals: bool = False, keep_ligands: bool = False,
                 keep_waters: bool = False):
        """Initialize the selector.
        
        Args:
            keep_metals: If True, keeps catalytically important metal ions.
                        Default False for standard docking preparation.
            keep_ligands: If True, keeps drug-like ligands (non-buffer/non-ion HETATM).
                         Default False for docking preparation (ligands must be removed).
                         Set True to preserve native ligands for visualization or 
                         reference pose comparison.
            keep_waters: If True, keeps the deposited waters. For analyses that
                         need them -- which waters two co-crystals agree on,
                         water bridges -- not for docking as-is.
        """
        self.keep_metals = keep_metals
        self.keep_ligands = keep_ligands
        self.keep_waters = keep_waters
    
    def accept_residue(self, residue):
        """Accept residues based on configuration."""
        resname = residue.get_resname().strip()
        hetflag = residue.id[0]
        
        # Always keep standard amino acid residues (ATOM records)
        if hetflag == ' ':
            return True
        
        # Water (flagged as 'W' or HETATM with HOH/DOD) only when asked for
        if hetflag == 'W' or resname in WATER_RESIDUES:
            return self.keep_waters
        
        # Handle hetero residues (ligands, ions, additives)
        if hetflag.startswith('H_'):
            # Check if it's a catalytically important metal ion
            if resname in CATALYTIC_METAL_IONS:
                return self.keep_metals
            
            # Check if it's a common buffer/additive (always remove these)
            if resname in COMMON_NON_DRUG_LIGANDS:
                return False
            
            # It's a drug-like ligand - keep or remove based on keep_ligands
            return self.keep_ligands
        
        return True


# Keep old class name for backwards compatibility, but use new logic
class NonWaterSelect(CleanForDockingSelect):
    """Backwards-compatible alias - now removes water AND ligands."""
    pass


# Assembly modes exposed by fetch_and_clean_pdb
AssemblyMode = Literal["complete", "first_model", "asymmetric_unit"]
SourceFormat = Literal["pdb", "mmcif"]

VALID_ASSEMBLY_MODES: tuple[AssemblyMode, ...] = (
    "complete",
    "first_model",
    "asymmetric_unit",
)

# Legacy PDB format permits a single character in column 22 (62 usable IDs)
# and 5-digit atom serial numbers (1..99,999).
_PDB_CHAIN_POOL: str = string.ascii_uppercase + string.ascii_lowercase + string.digits
_MAX_PDB_CHAINS: int = len(_PDB_CHAIN_POOL)
_MAX_PDB_ATOMS: int = 99_999

_CIF_TOKEN_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"|(\S+)")


class StructureNormalizationError(Exception):
    """Actionable failure when normalizing a fetched RCSB structure to single-model PDB."""


@dataclass(frozen=True)
class NormalizedStructure:
    """Result of normalizing an RCSB structure to a single-MODEL PDB-compatible layout."""

    structure: Structure
    models_in_source: int
    models_kept: int
    was_flattened: bool
    is_nmr_ensemble: bool
    chain_remapping: list[dict[str, Any]]
    available_chains: list[str]
    kept_chains: list[str]
    source_chains_by_model: list[list[str]]


def _tokenize_cif_line(line: str) -> list[str]:
    """Tokenize a single mmCIF data line, honoring single- and double-quoted strings."""
    return [a or b or c for a, b, c in _CIF_TOKEN_RE.findall(line)]


def _extract_experimental_method(content: str, source_format: SourceFormat) -> str | None:
    """Extract the experimental method string directly from a PDB or mmCIF file header.

    Reading the coordinate file itself (rather than relying on a GraphQL round-trip)
    keeps NMR ensemble detection reliable offline and in unit tests.
    """
    if source_format == "pdb":
        parts = [
            line[10:].strip()
            for line in content.splitlines()
            if line.startswith("EXPDTA")
        ]
        joined = " ".join(p for p in parts if p)
        return joined or None

    lines = content.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        stripped = lines[i].strip()
        if stripped == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if "_exptl.method" in headers:
                method_col = headers.index("_exptl.method")
                methods: list[str] = []
                while i < n:
                    row = lines[i].strip()
                    if (
                        not row
                        or row.startswith("#")
                        or row.startswith("_")
                        or row.startswith("loop_")
                        or row.startswith("data_")
                    ):
                        break
                    tokens = _tokenize_cif_line(row)
                    if method_col < len(tokens):
                        val = tokens[method_col].strip()
                        if val and val not in ("?", "."):
                            methods.append(val)
                    i += 1
                if methods:
                    return "; ".join(methods)
            continue

        if stripped.startswith("_exptl.method") and (
            len(stripped) == len("_exptl.method") or stripped[len("_exptl.method")].isspace()
        ):
            tokens = _tokenize_cif_line(stripped)
            if len(tokens) >= 2:
                val = tokens[1].strip()
                return val if val not in ("?", ".") else None
            # Value on the following line (including semicolon-delimited text field)
            if i + 1 < n:
                nxt = lines[i + 1].strip()
                if nxt.startswith(";"):
                    val = nxt[1:].strip()
                    return val or None
                nxt_tokens = _tokenize_cif_line(nxt)
                if nxt_tokens:
                    val = nxt_tokens[0].strip()
                    return val if val not in ("?", ".") else None
        i += 1
    return None


def _is_nmr_method(method: str | None) -> bool:
    """Return True when the experimental method indicates an NMR ensemble."""
    return bool(method and "NMR" in method.upper())


async def _fetch_structure_text(
    client: httpx.AsyncClient,
    pdb_id: str,
    assembly_id: int,
    assembly_mode: AssemblyMode,
) -> tuple[str, SourceFormat]:
    """Download and decompress a PDB or mmCIF file from RCSB.

    For biological assemblies (`complete` / `first_model`), prefers the legacy
    `.pdb{assembly_id}.gz` file and falls back on 404 to `-assembly{assembly_id}.cif.gz`
    (needed for large cryo-EM / >62-chain / >99,999-atom entries).
    For `asymmetric_unit`, downloads the deposited `{pdb_id}.pdb.gz` with a 404
    fallback to `{pdb_id}.cif.gz`.
    """
    if assembly_mode == "asymmetric_unit":
        pdb_url = f"https://files.rcsb.org/download/{pdb_id}.pdb.gz"
        cif_url = f"https://files.rcsb.org/download/{pdb_id}.cif.gz"
        not_found_msg = (
            f"PDB structure {pdb_id} was not found on RCSB. Verify the 4-character PDB ID."
        )
    else:
        pdb_url = f"https://files.rcsb.org/download/{pdb_id}.pdb{assembly_id}.gz"
        cif_url = f"https://files.rcsb.org/download/{pdb_id}-assembly{assembly_id}.cif.gz"
        not_found_msg = (
            f"PDB structure {pdb_id} not found or assembly {assembly_id} "
            f"does not exist. Try assembly_id=1 or verify the PDB ID."
        )

    source_format: SourceFormat = "pdb"
    response = await client.get(pdb_url)
    if response.status_code == 404:
        source_format = "mmcif"
        response = await client.get(cif_url)
        if response.status_code == 404:
            raise FileNotFoundError(not_found_msg)

    response.raise_for_status()
    raw_bytes = response.content
    if raw_bytes[:2] == b"\x1f\x8b":
        text = gzip.decompress(raw_bytes).decode("utf-8")
    else:
        text = raw_bytes.decode("utf-8")
    return text, source_format


def _assign_pdb_chain_ids(
    entries: list[tuple[int, str, Any]],
) -> list[tuple[int, str, str, Any]]:
    """Deterministically assign unique 1-character PDB chain IDs via a two-pass scheme.

    Pass 1 reserves native 1-character chain IDs (prioritizing earlier MODELs so
    MODEL 1 keeps its original chain IDs and no multi-character mmCIF chain ID
    can steal a native single-character ID from another chain).
    Pass 2 assigns remaining entries (colliding chains in MODEL 2+ and multi-char
    mmCIF auth_asym_ids like 'A-2') the next unused ID from A-Z, a-z, 0-9.
    """
    if len(entries) > _MAX_PDB_CHAINS:
        raise ValueError(
            f"Cannot assign unique 1-character PDB chain IDs to {len(entries)} chains "
            f"(limit: {_MAX_PDB_CHAINS})."
        )

    assigned: list[str | None] = [None] * len(entries)
    used: set[str] = set()

    # Pass 1: preserve valid, non-colliding single-character IDs (MODEL 1 wins ties).
    for idx, (_model_num, orig_id, _chain) in enumerate(entries):
        if len(orig_id) == 1 and (orig_id in _PDB_CHAIN_POOL or orig_id == " ") and orig_id not in used:
            assigned[idx] = orig_id
            used.add(orig_id)

    # Pass 2: assign deterministic fresh 1-character IDs to collisions & multi-char IDs.
    pool_iter = (ch for ch in _PDB_CHAIN_POOL if ch not in used)
    for idx, (_model_num, _orig_id, _chain) in enumerate(entries):
        if assigned[idx] is None:
            new_id = next(pool_iter)
            assigned[idx] = new_id
            used.add(new_id)

    return [
        (model_num, orig_id, assigned[idx], chain_obj)  # type: ignore[misc]
        for idx, (model_num, orig_id, chain_obj) in enumerate(entries)
    ]


def _normalize_structure(
    structure: Structure,
    *,
    pdb_id: str,
    assembly_id: int,
    assembly_mode: AssemblyMode,
    is_nmr: bool,
    requested_chains: list[str] | None,
) -> NormalizedStructure:
    """Normalize a parsed RCSB structure into a single-MODEL, PDB-compatible Structure.

    Handles crystallographic BIOMT multi-MODEL flattening, NMR ensemble protection,
    mmCIF multi-character chain ID remapping, optional chain filtering, and the
    62-chain legacy PDB limit.
    """
    models = list(structure.get_models())
    models_in_source = len(models)
    if models_in_source == 0:
        raise StructureNormalizationError(
            f"Structure {pdb_id} contains no coordinate models."
        )

    source_chains_by_model: list[list[str]] = [
        [chain.id for chain in model] for model in models
    ]

    is_nmr_ensemble = False
    was_flattened = False

    if models_in_source == 1:
        models_to_process = [models[0]]
    elif assembly_mode == "first_model":
        models_to_process = [models[0]]
    elif assembly_mode == "asymmetric_unit":
        # Deposited asymmetric units only contain multiple MODELs for conformational
        # ensembles (NMR / integrative); never flatten ensemble states into chains.
        models_to_process = [models[0]]
        is_nmr_ensemble = is_nmr
    elif is_nmr:
        models_to_process = [models[0]]
        is_nmr_ensemble = True
    else:
        # assembly_mode == "complete", non-NMR, multi-MODEL BIOMT assembly
        models_to_process = models
        was_flattened = True

    models_kept = len(models_to_process)

    # Collect (1-based model index, original chain id, chain object) in deterministic order.
    raw_entries: list[tuple[int, str, Any]] = [
        (model_idx, chain.id, chain)
        for model_idx, model in enumerate(models_to_process, start=1)
        for chain in model
    ]

    if not raw_entries:
        raise StructureNormalizationError(
            f"Structure {pdb_id} contains no chains in the selected model(s)."
        )

    model1_preview = ", ".join(source_chains_by_model[0][:20])
    if len(source_chains_by_model[0]) > 20:
        model1_preview += f", ... ({len(source_chains_by_model[0])} total in MODEL 1)"

    if len(raw_entries) > _MAX_PDB_CHAINS:
        if requested_chains:
            # Pre-filter against source chain IDs so callers can extract a subset from
            # large mmCIF complexes (e.g. ribosomes with >62 chains).
            by_orig: dict[str, list[tuple[int, str, Any]]] = {}
            for entry in raw_entries:
                by_orig.setdefault(entry[1], []).append(entry)

            missing = [req for req in requested_chains if req not in by_orig]
            if missing:
                sample = ", ".join(list(by_orig.keys())[:25])
                if len(by_orig) > 25:
                    sample += f", ... ({len(by_orig)} unique chain IDs total)"
                raise StructureNormalizationError(
                    f"Requested chain(s) not found in {pdb_id}: {', '.join(missing)}. "
                    f"Available source chain IDs include: {sample}."
                )

            selected_raw: list[tuple[int, str, Any]] = []
            for req in requested_chains:
                selected_raw.extend(by_orig[req])

            if len(selected_raw) > _MAX_PDB_CHAINS:
                raise StructureNormalizationError(
                    f"Requested chain(s) ({', '.join(requested_chains)}) in {pdb_id} "
                    f"still span {len(selected_raw)} symmetry copies across "
                    f"{models_kept} models, exceeding the {_MAX_PDB_CHAINS}-chain PDB limit. "
                    f"Retry with assembly_mode='first_model' or assembly_mode='asymmetric_unit'."
                )

            assigned_selected = _assign_pdb_chain_ids(selected_raw)
            available_chains = list(dict.fromkeys(e[1] for e in raw_entries))
        else:
            source_desc = (
                f"Biological assembly {assembly_id} of {pdb_id}"
                if assembly_mode != "asymmetric_unit"
                else f"Asymmetric unit of {pdb_id}"
            )
            raise StructureNormalizationError(
                f"{source_desc} contains {len(raw_entries)} chains across "
                f"{models_kept} model(s), exceeding the {_MAX_PDB_CHAINS} single-character "
                f"chain ID limit of legacy PDB format. Retry with "
                f"assembly_mode='first_model', assembly_mode='asymmetric_unit', or "
                f"chains=[...] (MODEL 1 chains: {model1_preview})."
            )
    else:
        assigned_all = _assign_pdb_chain_ids(raw_entries)
        available_chains = [new_id for _m, _orig, new_id, _c in assigned_all]

        if requested_chains:
            by_new = {entry[2]: entry for entry in assigned_all}
            by_orig_assigned: dict[str, list[tuple[int, str, str, Any]]] = {}
            for entry in assigned_all:
                by_orig_assigned.setdefault(entry[1], []).append(entry)

            selected_entries: list[tuple[int, str, str, Any]] = []
            seen_new: set[str] = set()
            missing = []

            for req in requested_chains:
                if req in by_new:
                    entry = by_new[req]
                    if entry[2] not in seen_new:
                        selected_entries.append(entry)
                        seen_new.add(entry[2])
                elif req in by_orig_assigned:
                    for entry in by_orig_assigned[req]:
                        if entry[2] not in seen_new:
                            selected_entries.append(entry)
                            seen_new.add(entry[2])
                else:
                    missing.append(req)

            if missing:
                remaps = [
                    f"MODEL {m} chain {orig} -> {new}"
                    if m > 1
                    else f"{orig} -> {new}"
                    for m, orig, new, _c in assigned_all
                    if new != orig
                ]
                remap_note = f" (remapped: {', '.join(remaps)})" if remaps else ""
                raise StructureNormalizationError(
                    f"Requested chain(s) not found in {pdb_id}: {', '.join(missing)}. "
                    f"Available chains: {', '.join(available_chains)}{remap_note}."
                )
            assigned_selected = selected_entries
        else:
            assigned_selected = assigned_all

    # Build a fresh single-MODEL Structure so PDBIO emits no MODEL/ENDMDL wrappers.
    normalized = Structure(pdb_id)
    out_model = Model(0)
    normalized.add(out_model)

    chain_remapping: list[dict[str, Any]] = []
    kept_chains: list[str] = []

    for model_idx, orig_id, new_id, chain_obj in assigned_selected:
        parent_model = chain_obj.get_parent()
        if parent_model is not None and chain_obj.id in parent_model:
            parent_model.detach_child(chain_obj.id)
        chain_obj.id = new_id
        out_model.add(chain_obj)
        kept_chains.append(new_id)
        if new_id != orig_id:
            chain_remapping.append(
                {
                    "chain": new_id,
                    "source_model": model_idx,
                    "source_chain": orig_id,
                }
            )

    return NormalizedStructure(
        structure=normalized,
        models_in_source=models_in_source,
        models_kept=models_kept,
        was_flattened=was_flattened,
        is_nmr_ensemble=is_nmr_ensemble,
        chain_remapping=chain_remapping,
        available_chains=available_chains,
        kept_chains=kept_chains,
        source_chains_by_model=source_chains_by_model,
    )


class SearchRcsbTool(BaseTool):
    """Proxy the RCSB Search API, passing the agent's query through verbatim.

    The agent writes the RCSB query DSL directly, so any attribute and operator
    the Search API supports is reachable without a code change here. This tool
    adds no filters: what counts as a usable structure depends on the task, and
    the previous hard-coded X-ray/resolution/organism filters answered that
    question wrongly for every cryo-EM target.

    Hits are enriched from the Data API, because the Search API returns
    identifiers only. Results come back as a flat ranked list -- no apo/holo
    bucketing, no de-duplication -- alongside `total_count` and a breakdown of
    the match set by experimental method.

    Data Flow:
        Input: RCSB query object, return_type, request_options (text)
        Output: JSON list of hits with per-entry facts (text, no storage needed)
    """

    @property
    def name(self) -> str:
        return "search_rcsb"

    @property
    def summary_template(self) -> str:
        return "Searching RCSB PDB..."

    def format_summary(self, arguments: dict[str, Any]) -> str:
        """Name the thing being searched for, when the query makes it obvious.

        The query is an arbitrarily nested object, so there is no argument to
        interpolate. The first terminal value in it is usually the gene symbol,
        accession or free text the user would recognize.
        """
        value = _first_query_value(arguments.get("query"))
        if value:
            return f"Searching RCSB PDB for {value}..."
        return self.summary_template

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.TEXT_ONLY

    @property
    def max_response_tokens(self) -> int:
        return _MAX_RESPONSE_TOKENS

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "search_rcsb",
                "description": (
                    "Search the RCSB PDB using the RCSB Search API query language. "
                    "You write the query; this tool adds NO filters of its own. Each hit "
                    "comes back with its experimental method, resolution, release date, "
                    "ligands and is_holo flag, plus the total match count and a breakdown "
                    "of the whole match set by experimental method.\n\n"
                    "**DO NOT filter by experimental method unless the task requires it.** "
                    "Most large or membrane proteins are solved only by cryo-EM: TRPV1 has "
                    "84 PDB entries, 80 of them cryo-EM. Search unfiltered first, read the "
                    "experimental_method breakdown, and narrow only if you must.\n\n"
                    "**QUERY SHAPE.** A terminal node matches one attribute:\n"
                    '{\"type\": \"terminal\", \"service\": \"text\", \"parameters\": '
                    '{\"attribute\": \"<attr>\", \"operator\": \"<op>\", \"value\": <val>}}\n'
                    "A group node combines them:\n"
                    '{\"type\": \"group\", \"logical_operator\": \"and\", \"nodes\": [ ... ]}\n'
                    "Add \"negation\": true to invert a terminal; \"case_sensitive\": true for "
                    "exact_match (useful for gene symbols, which are upper-case in human).\n\n"
                    "**SERVICES.** text (structure attributes), text_chem (chemical component "
                    "attributes), full_text (unstructured, use {\"value\": \"free text\"} with no "
                    "attribute), sequence, seqmotif, structure, strucmotif, chemical.\n\n"
                    "**OPERATORS.** exact_match, in (value is a list), contains_words, "
                    "contains_phrase, equals, greater, less, greater_or_equal, less_or_equal, "
                    "range ({\"from\": x, \"to\": y, \"include_lower\": true}), exists (no value).\n\n"
                    "**KEY ATTRIBUTES.**\n"
                    "- rcsb_entity_source_organism.rcsb_gene_name.value — gene symbol, e.g. 'EGFR'\n"
                    "- rcsb_entity_source_organism.taxonomy_lineage.name — organism, e.g. 'Homo sapiens'\n"
                    "- rcsb_entity_source_organism.taxonomy_lineage.id — taxon ID as a string, e.g. '9606'\n"
                    "- rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers"
                    ".database_accession — UniProt accession, e.g. 'P00533'\n"
                    "- rcsb_entry_info.experimental_method — one of: X-ray, EM, NMR, Neutron, "
                    "Multiple methods, Integrative, Other\n"
                    "- exptl.method — finer-grained: X-RAY DIFFRACTION, ELECTRON MICROSCOPY, "
                    "SOLUTION NMR, SOLID-STATE NMR, NEUTRON DIFFRACTION, ELECTRON CRYSTALLOGRAPHY\n"
                    "- rcsb_entry_info.resolution_combined — Angstroms; absent for NMR, so any "
                    "resolution filter silently excludes NMR entries\n"
                    "- rcsb_entry_info.structure_determination_methodology — experimental, "
                    "integrative, computational. Computed models are excluded from results "
                    'unless request_options.results_content_type includes "computational"\n'
                    "- rcsb_accession_info.initial_release_date — ISO date, e.g. '2020-01-01'\n"
                    "- rcsb_nonpolymer_entity_annotation.comp_id — bound ligand CCD code, e.g. 'STI'\n"
                    "- rcsb_entry_info.nonpolymer_entity_count — >0 selects entries with ligands\n"
                    "- rcsb_binding_affinity.value — measured affinity from BindingDB\n"
                    "- rcsb_entry_info.polymer_entity_count_protein — protein chain count\n"
                    "- rcsb_struct_symmetry.symbol, struct.title, rcsb_entry_info.assembly_count\n"
                    "That list is the common subset of roughly 1900 searchable attributes. "
                    "To search for others by keyword, call this tool with `find_attributes` "
                    "instead of `query` — e.g. find_attributes='membrane' or 'symmetry'. "
                    "An attribute or operator RCSB does not accept is not a dead end either: "
                    "it replies naming exactly what it rejected, so you can correct and retry.\n\n"
                    "**EXAMPLE 1 — every human EGFR structure, method-agnostic, best resolution first:**\n"
                    '{\"query\": {\"type\": \"group\", \"logical_operator\": \"and\", \"nodes\": ['
                    '{\"type\": \"terminal\", \"service\": \"text\", \"parameters\": {\"attribute\": '
                    '\"rcsb_entity_source_organism.rcsb_gene_name.value\", \"operator\": \"exact_match\", '
                    '\"value\": \"EGFR\", \"case_sensitive\": true}}, {\"type\": \"terminal\", \"service\": '
                    '\"text\", \"parameters\": {\"attribute\": '
                    '\"rcsb_entity_source_organism.taxonomy_lineage.name\", \"operator\": \"exact_match\", '
                    '\"value\": \"Homo sapiens\"}}]}, \"request_options\": {\"sort\": [{\"sort_by\": '
                    '\"rcsb_entry_info.resolution_combined\", \"direction\": \"asc\"}]}}\n\n'
                    "**EXAMPLE 2 — cryo-EM TRPV1 entries with a bound ligand, better than 3.5 A:**\n"
                    '{\"query\": {\"type\": \"group\", \"logical_operator\": \"and\", \"nodes\": ['
                    '{\"type\": \"terminal\", \"service\": \"text\", \"parameters\": {\"attribute\": '
                    '\"rcsb_entity_source_organism.rcsb_gene_name.value\", \"operator\": \"exact_match\", '
                    '\"value\": \"TRPV1\"}}, {\"type\": \"terminal\", \"service\": \"text\", \"parameters\": '
                    '{\"attribute\": \"rcsb_entry_info.experimental_method\", \"operator\": \"exact_match\", '
                    '\"value\": \"EM\"}}, {\"type\": \"terminal\", \"service\": \"text\", \"parameters\": '
                    '{\"attribute\": \"rcsb_entry_info.resolution_combined\", \"operator\": '
                    '\"less_or_equal\", \"value\": 3.5}}, {\"type\": \"terminal\", \"service\": \"text\", '
                    '\"parameters\": {\"attribute\": \"rcsb_entry_info.nonpolymer_entity_count\", '
                    '\"operator\": \"greater\", \"value\": 0}}]}}\n\n'
                    "Pass a chosen pdb_id to fetch_and_clean_pdb to download it. For docking, "
                    "prefer a hit with is_holo=true: fetch_and_clean_pdb derives binding site "
                    "coordinates from the ligand it removes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "object",
                            "description": (
                                "An RCSB Search API query node, passed through verbatim. Either a "
                                "terminal node (type/service/parameters) or a group node "
                                "(type/logical_operator/nodes). See the examples above. Required "
                                "unless you are using find_attributes."
                            ),
                        },
                        "find_attributes": {
                            "type": "string",
                            "description": (
                                "Instead of searching, look up searchable attributes whose name or "
                                "description contains this keyword, and return their types and "
                                "allowed values. Use this when you need to filter on something the "
                                "key attribute list above does not cover. Pass this OR query, not both."
                            ),
                        },
                        "return_type": {
                            "type": "string",
                            "enum": list(RETURN_TYPES),
                            "description": (
                                "Granularity of the returned identifiers. Default 'entry', which "
                                "returns PDB IDs and is the only type enriched with per-entry "
                                "facts; the others return identifiers only. 'polymer_entity' gives "
                                "PDBID_N, 'assembly' gives PDBID-N, 'polymer_instance' gives "
                                "PDBID.CHAIN, 'mol_definition' gives ligand CCD codes."
                            ),
                        },
                        "request_options": {
                            "type": "object",
                            "description": (
                                "RCSB request_options, passed through verbatim. Supports:\n"
                                '- paginate: {\"start\": 0, \"rows\": 10} — rows is capped at '
                                f"{MAX_ROWS} (default {DEFAULT_ROWS}); page with start\n"
                                '- sort: [{\"sort_by\": \"<attribute>\", \"direction\": \"asc\"}] — '
                                "sorts server-side over the whole match set, not just this page. "
                                "Default is relevance score\n"
                                '- facets: [{\"name\": \"...\", \"aggregation_type\": \"terms\", '
                                '\"attribute\": \"...\"}] — counts across the match set. If you omit '
                                "this, a breakdown by experimental method is added for you\n"
                                '- results_content_type: [\"experimental\", \"computational\"] — add '
                                '\"computational\" to include AlphaFold DB / ModelArchive models\n'
                                '- group_by / group_by_return_type — de-duplicate by sequence '
                                "identity or UniProt accession\n"
                                "- return_counts: true — total count only, no hits"
                            ),
                        },
                    },
                    # Not ["query"]: find_attributes is the other valid way to
                    # call this tool. execute() enforces that one of them is set.
                    "required": [],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Run the agent's query against the RCSB Search API and enrich the hits."""
        needle = (arguments.get("find_attributes") or "").strip()
        if needle:
            return await self._find_attributes(needle)

        query = arguments.get("query")
        if not isinstance(query, dict) or not query:
            return ToolResult.error(
                "A 'query' object is required: an RCSB Search API terminal node "
                '{"type": "terminal", "service": "text", "parameters": {...}} or a '
                'group node {"type": "group", "logical_operator": "and", "nodes": [...]}. '
                "To look up attribute names instead, pass find_attributes."
            )

        return_type = (arguments.get("return_type") or ENTRY_RETURN_TYPE).strip()
        if return_type not in RETURN_TYPES:
            return ToolResult.error(
                f"Unknown return_type '{return_type}'. Valid values: {', '.join(RETURN_TYPES)}."
            )

        request_options = _apply_request_guards(arguments.get("request_options"))
        payload = {
            "query": query,
            "return_type": return_type,
            "request_options": request_options,
        }

        try:
            result = await _run_search(payload)
        except RcsbSearchError as exc:
            logger.warning("RCSB search failed: %s", exc)
            return ToolResult.error(str(exc))
        except Exception as exc:
            logger.exception("Failed to search RCSB PDB")
            return ToolResult.error(f"Failed to search RCSB PDB: {exc}")

        if result is None:
            return ToolResult.text(
                "No structures matched (total_count: 0). The query is valid but nothing "
                "in the PDB satisfies it. Loosen the most restrictive clause — an "
                "experimental method or resolution filter is the usual culprit — and retry."
            )

        total_count = result.get("total_count", 0)

        # Grouped-as-groups responses carry their own nested shape; report it
        # as-is rather than flattening away the grouping the agent asked for.
        if "group_set" in result:
            return self._format_groups(result, total_count)

        if request_options.get("return_counts"):
            return ToolResult.text(
                f"total_count: {total_count} entries match this query in the PDB.",
                metadata={"total_count": total_count},
            )

        identifiers = _result_identifiers(result.get("result_set"))
        if not identifiers:
            return ToolResult.text(
                f"total_count: {total_count}, but this page returned no hits. "
                "Lower paginate.start to page back into the result set."
            )

        hits: list[dict[str, Any]]
        enrichment_note = ""
        if return_type == ENTRY_RETURN_TYPE:
            try:
                hits = await _enrich_entries(identifiers)
            except (RcsbSearchError, httpx.HTTPError) as exc:
                # The search itself succeeded. Identifiers are still useful, so
                # hand them over rather than discarding a good result.
                logger.warning("RCSB Data API enrichment failed: %s", exc)
                hits = [{"pdb_id": pdb_id} for pdb_id in identifiers]
                enrichment_note = (
                    "\n\nNote: per-entry details are unavailable (the RCSB Data API did not "
                    f"respond: {exc}). The PDB IDs above are still valid."
                )
        else:
            hits = [{"identifier": identifier} for identifier in identifiers]

        return ToolResult.text(
            self._format_hits(
                hits=hits,
                total_count=total_count,
                shown=len(identifiers),
                start=(request_options.get("paginate") or {}).get("start", 0),
                return_type=return_type,
                facets=result.get("facets"),
                sorted_by_attribute=bool(request_options.get("sort")),
                subject=_first_query_value(query),
            )
            + enrichment_note,
            metadata={
                "total_count": total_count,
                "returned": len(identifiers),
                "return_type": return_type,
                "identifiers": identifiers,
            },
        )

    async def _find_attributes(self, needle: str) -> ToolResult:
        """Answer an attribute-discovery request from the live search schema."""
        index = await _attribute_index()
        if index is None:
            return ToolResult.text(
                "Attribute lookup is unavailable right now (the RCSB search schema could "
                "not be fetched). Use the attributes listed in this tool's description, or "
                "try a query and read RCSB's error if it rejects the attribute."
            )

        matches = _match_attributes(index, needle)
        if not matches:
            return ToolResult.text(
                f"No searchable attribute mentions '{needle}'. Try a broader keyword — "
                "'resolution', 'organism', 'ligand', 'symmetry', 'method' — or search the "
                f"{len(index)} attributes by a word from the annotation you have in mind."
            )

        return ToolResult.text(
            f"{len(matches)} searchable attributes matching '{needle}':\n\n"
            f"{json.dumps(matches, indent=2)}\n\n"
            "Use one as the 'attribute' of a terminal node. Numeric attributes take "
            "equals/greater/less/range; string attributes take exact_match/in/contains_words. "
            "Where allowed_values is listed, the value must be one of them.",
            metadata={"matched": len(matches), "indexed": len(index)},
        )

    def _format_hits(
        self,
        hits: list[dict[str, Any]],
        total_count: int,
        shown: int,
        start: int,
        return_type: str,
        facets: Any,
        sorted_by_attribute: bool,
        subject: str | None,
    ) -> str:
        """Render the result header, facet breakdown and hit list.

        The header names the search subject because the query is a nested
        object: the findings ledger drops arguments too long to be a handle, so
        without this a recorded search says nothing about what was searched for.
        """
        header = f"Searched for '{subject}'. " if subject else ""
        header += f"total_count: {total_count} — showing {shown}"
        if start:
            header += f" starting at {start}"
        if start + shown < total_count:
            header += f" (page on with request_options.paginate.start={start + shown}"
            # Without a sort these are the highest-scoring hits, not the best by
            # any property, so paging is the only way to see the rest. With one,
            # this page really is the top of the whole match set.
            header += (
                ")"
                if sorted_by_attribute
                else "; these are the top hits by relevance score, so add "
                "request_options.sort to rank the whole match set by resolution or date)"
            )
        header += f". return_type: {return_type}."

        facet_text = _format_facets(facets)
        if facet_text:
            header += f"\n\nMatch set breakdown:\n{facet_text}"

        body = _as_json_lines(hits)

        if return_type != ENTRY_RETURN_TYPE:
            return (
                f"{header}\n\nOne JSON object per line:\n{body}\n\n"
                "These identifiers are not plain PDB IDs, so no per-entry details were "
                "fetched. Re-run with return_type='entry' for method, resolution and ligands."
            )

        return (
            f"{header}\n\nOne JSON object per line:\n{body}\n\n"
            "resolution is null for entries that have none (NMR, and some integrative "
            "models) — that is a property of the method, not a missing value. "
            "Pass a pdb_id to fetch_and_clean_pdb to download it."
        )

    def _format_groups(self, result: dict[str, Any], total_count: int) -> ToolResult:
        """Render a grouped response, preserving group membership."""
        groups = []
        for group in result.get("group_set") or []:
            if not isinstance(group, dict):
                continue
            members = _result_identifiers(group.get("result_set"))
            representative = (group.get("representative") or {}).get("identifier")
            groups.append(
                {
                    "group_id": group.get("identifier"),
                    "count": group.get("count", len(members)),
                    "representative": representative,
                    "members": members[:MAX_ROWS],
                }
            )

        group_by = result.get("group_by") or {}
        header = (
            f"total_count: {total_count} hits in {result.get('group_by_count', len(groups))} "
            f"groups (aggregation_method: {group_by.get('aggregation_method', 'unknown')}). "
            f"Showing {len(groups)} groups."
        )

        return ToolResult.text(
            f"{header}\n\nOne JSON object per line:\n{_as_json_lines(groups)}\n\n"
            "Each group is a set of redundant hits. Take one representative per group for a "
            "non-redundant set, or set group_by_return_type='representatives' to get that "
            "directly with full per-entry details.",
            metadata={"total_count": total_count, "group_count": len(groups)},
        )


class FetchAndCleanPdbTool(BaseTool):
    """Fetch and clean a PDB/mmCIF structure from RCSB into a single-MODEL PDB.

    Defaults to the complete biological assembly (`assembly_mode='complete'`),
    flattening non-NMR multi-MODEL crystallographic BIOMT copies into a single
    MODEL with unique 1-character chain IDs so downstream tools (Vina, PLIP,
    OpenMM, Mol*, crystal_waters, prepare_receptor) all see the full complex.
    Callers may also elect `assembly_mode='first_model'`,
    `assembly_mode='asymmetric_unit'`, or filter to specific `chains`.

    Data Flow:
        Input: PDB ID, assembly/chain options (text)
        Output: Stores cleaned single-MODEL PDB, returns reference
    """

    @property
    def name(self) -> str:
        return "fetch_and_clean_pdb"

    @property
    def summary_template(self) -> str:
        return "Fetching and cleaning PDB structure {pdb_id}..."

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.OUTPUT_STORES

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "fetch_and_clean_pdb",
                "description": (
                    "Retrieve RCSB coordinates. Default: cleaned single-model PDB with "
                    "catalytic metals retained and removed-ligand site coordinates reported. "
                    "NMR ensembles keep model 1. assembly_mode: complete (default), first_model or asymmetric_unit; see parameters for details.\n\n"
                    "For design and exact numbering, output_mode='native_mmcif' preserves "
                    "untouched deposited asymmetric-unit bytes and entity metadata. "
                    "Optionally map target_chain into an observed-construct sequence and "
                    "author/label residue map. Use structure_ref instead of pdb_id to "
                    "inspect an existing native artifact. Native mode rejects cleaning, "
                    "assembly and chain-filter options."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "output_mode": {
                            "type": "string", "enum": ["cleaned_pdb", "native_mmcif"], "default": "cleaned_pdb",
                            "description": "native_mmcif preserves untouched deposited coordinates, numbering and entities, without cleaning or chain filtering. Optionally map an observed chain for design.",
                        },
                        "structure_ref": {"type": "string", "description": "Existing session-owned native mmCIF to inspect instead of downloading; requires native_mmcif mode.", "x-aevom-reference": {"data_type": "mmcif"}},
                        "target_chain": {"type": "string", "description": "Author chain to validate and store as an exact observed-construct sequence plus residue map in native_mmcif mode."},
                        "partner_chain": {"type": "string", "description": "Optional distinct native protein partner author chain, validated alongside target_chain."},
                        "pdb_id": {
                            "type": "string",
                            "description": (
                                "4-character PDB ID (e.g., '4I22', '2VCI'). "
                                "Can be obtained from search_rcsb."
                            ),
                        },
                        "assembly_id": {
                            "type": "integer",
                            "description": (
                                "Biological assembly number (default 1). Ignored when "
                                "assembly_mode='asymmetric_unit'."
                            ),
                        },
                        "assembly_mode": {
                            "type": "string",
                            "enum": list(VALID_ASSEMBLY_MODES),
                            "description": (
                                "Default complete: full biological assembly, flattening "
                                "non-NMR MODEL copies into one model with unique chain IDs. "
                                "first_model: model 1 of that assembly (one symmetry copy "
                                "where BIOMT copies use MODELs). asymmetric_unit: deposited "
                                "coordinates, ignoring assembly_id. NMR always keeps model 1."
                            ),
                        },
                        "chains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Optional case-sensitive list of chain IDs to retain "
                                "(e.g., ['A'] or ['A', 'B']). Isolates a single protomer or "
                                "specific subunits from crystallographic or non-crystallographic "
                                "assemblies, and lets you extract subsets from >62-chain mmCIF "
                                "structures."
                            ),
                        },
                        "keep_ligands": {
                            "type": "boolean",
                            "description": (
                                "Keep drug-like ligands. Default false (removes ligands for "
                                "vina_dock and returns their binding-site coordinates). Set "
                                "true for holo visualization, pose comparison, or "
                                "plip_interactions. Crystallization additives (buffers, ions) "
                                "are always removed."
                            ),
                        },
                        "keep_waters": {
                            "type": "boolean",
                            "description": (
                                "Keep deposited water molecules. Default false. Set true only "
                                "for water analysis (crystal_waters, plip_interactions water "
                                "bridges). Not for docking as-is: pick waters with "
                                "prepare_receptor and call vina_dock(remove_water=false)."
                            ),
                        },
                        "keep_metals": {
                            "type": "boolean",
                            "description": (
                                "Keep catalytically important metal ions (ZN, MG, CA, MN, FE, CU, "
                                "etc.). Default true so metalloenzyme/kinase active-site ions are "
                                "preserved; set false to strip all metal ions."
                            ),
                        },
                        "description": {
                            "type": "string",
                            "description": (
                                "Short description of the structure for reference tracking "
                                "(e.g., 'HSP90a receptor cleaned for docking')."
                            ),
                        },
                    },
                },
            },
        }

    async def _native_mmcif(self, arguments: dict[str, Any]) -> ToolResult:
        from .structure_mapping import native_identity, observed_chain
        from .http_common import bounded_get

        if self._storage is None:
            return ToolResult.error("Storage service not available")
        if any(arguments.get(key) is not None for key in ("chains", "keep_ligands", "keep_waters", "keep_metals", "assembly_id", "assembly_mode")):
            return ToolResult.invalid_arguments("Native mmCIF mode preserves the deposited asymmetric unit untouched; omit cleaning, assembly and chain-filter options")
        ref = arguments.get("structure_ref")
        pdb_id = str(arguments.get("pdb_id") or "").strip().upper()
        if bool(ref) == bool(pdb_id):
            return ToolResult.invalid_arguments("Provide exactly one of pdb_id or structure_ref in native mode")
        if arguments.get("partner_chain") and not arguments.get("target_chain"):
            return ToolResult.invalid_arguments("partner_chain requires target_chain")
        try:
            session_id = self._session_id or getattr(self._storage, "session_id", None)
            if ref:
                if self._storage.get_data_type(ref) not in {"mmcif", "cif", "annotated_cif", "pdb"}:
                    raise ValueError("structure_ref must be a stored native structure")
                content, meta = await self._storage.retrieve_with_metadata(ref)
                meta = dict(meta or {})
            else:
                if not re.fullmatch(r"[A-Z0-9]{4}", pdb_id):
                    raise ValueError("Valid 4-character PDB ID is required")
                url = f"https://files.rcsb.org/download/{pdb_id}.cif"
                async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as client:
                    content = await bounded_get(client, url, max_bytes=50 * 1024 * 1024)
                meta = {"source": "rcsb_native", "pdb_id": pdb_id, "source_url": url,
                        "session_id": session_id, "sha256": hashlib.sha256(content).hexdigest()}
            if not content.lstrip().startswith(b"data_"):
                raise ValueError("Native mode requires original mmCIF, including entity metadata")
            info = None
            target = arguments.get("target_chain")
            partner = arguments.get("partner_chain") or ""
            if target is not None:
                if not isinstance(target, str) or not target.strip() or not isinstance(partner, str):
                    raise ValueError("Use nonempty author target_chain and an optional author partner_chain")
                info = await asyncio.to_thread(observed_chain, content, target, partner)
                identity = await asyncio.to_thread(native_identity, content, info["target_label_chain"])
            if not ref:
                ref = await self._storage.store("mmcif", content, meta, description=arguments.get("description") or f"Untouched native {pdb_id} asymmetric unit")
            result_meta = {"native_ref": ref, "sha256": hashlib.sha256(content).hexdigest()}
            if info is not None:
                sequence_ref = await self._storage.store("sequence", info["sequence"].encode("ascii"),
                    {"source": "observed_structure", "source_ref": ref, "session_id": session_id,
                     "target_chain": target, "scope": "observed_construct", "native_identity": identity},
                    description=f"Exact observed chain {target}; no missing residues invented")
                mapping_ref = await self._storage.store("json", json.dumps({**info, "source_ref": ref, "sequence_ref": sequence_ref, "native_identity": identity}).encode(),
                    {"source": self.name, "source_ref": ref, "session_id": session_id}, description="Native author/label/observed residue map")
                result_meta.update(sequence_ref=sequence_ref, mapping_ref=mapping_ref, target_chain=target,
                    target_length=info["target_length"], native_identity=identity, warnings=info["warnings"])
            return ToolResult.data_reference(reference=ref, data_type="mmcif",
                message="Native mmCIF preserved untouched. " + json.dumps(result_meta), metadata=result_meta)
        except Exception as exc:
            return ToolResult.error(f"Cannot obtain native mmCIF or map observed chain: {exc}")

    async def _get_entry_facts(self, pdb_id: str) -> tuple[str, float | None]:
        """The entry title and resolution, or ("", None) when they cannot be found.

        Descriptive metadata only, so a failure here must not stop the download
        that follows. The resolution matters more than it looks: the assembly
        file carries no REMARK 2, so without this the cleaned structure cannot
        say how well its waters are determined.
        """
        try:
            entries = await _graphql(_ENTRY_TITLE_QUERY, [pdb_id])
        except (RcsbSearchError, httpx.HTTPError) as exc:
            logger.warning("Could not fetch title for %s: %s", pdb_id, exc)
            return "", None
        if not entries:
            return "", None
        title = (entries[0].get("struct") or {}).get("title") or ""
        combined = (entries[0].get("rcsb_entry_info") or {}).get("resolution_combined") or []
        resolution = float(combined[0]) if combined and combined[0] is not None else None
        return title, resolution

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Fetch and clean a PDB/mmCIF structure into a single-MODEL PDB."""
        output_mode = arguments.get("output_mode", "cleaned_pdb")
        if output_mode == "native_mmcif":
            return await self._native_mmcif(arguments)
        if output_mode != "cleaned_pdb" or any(arguments.get(key) is not None for key in ("structure_ref", "target_chain", "partner_chain")):
            return ToolResult.invalid_arguments("Use output_mode='native_mmcif' with structure_ref or observed-chain mapping options")
        pdb_id = str(arguments.get("pdb_id") or "").strip().upper()
        assembly_id = arguments.get("assembly_id", 1)
        assembly_mode_raw = arguments.get("assembly_mode", "complete")
        chains_raw = arguments.get("chains")
        keep_ligands = bool(arguments.get("keep_ligands", False))
        keep_waters = bool(arguments.get("keep_waters", False))
        keep_metals = bool(arguments.get("keep_metals", True))
        description = arguments.get("description")

        if not pdb_id or len(pdb_id) != 4:
            return ToolResult.error("Valid 4-character PDB ID is required")

        if isinstance(assembly_id, bool) or not isinstance(assembly_id, int) or assembly_id < 1:
            return ToolResult.invalid_arguments(
                f"assembly_id must be a positive integer (e.g., 1); got {assembly_id!r}."
            )

        assembly_mode: AssemblyMode = "complete" if assembly_mode_raw is None else assembly_mode_raw
        if not isinstance(assembly_mode, str) or assembly_mode not in VALID_ASSEMBLY_MODES:
            return ToolResult.invalid_arguments(
                f"assembly_mode must be one of {', '.join(VALID_ASSEMBLY_MODES)}; "
                f"got {assembly_mode!r}."
            )

        requested_chains: list[str] | None = None
        if chains_raw is not None:
            if not isinstance(chains_raw, list) or len(chains_raw) == 0:
                return ToolResult.invalid_arguments(
                    "chains must be a non-empty list of chain IDs (e.g., ['A']), "
                    "or omitted to keep all chains."
                )
            parsed_chains: list[str] = []
            for item in chains_raw:
                if not isinstance(item, str) or not item.strip():
                    return ToolResult.invalid_arguments(
                        "Each entry in chains must be a non-empty chain ID string."
                    )
                cid = item.strip()
                if cid not in parsed_chains:
                    parsed_chains.append(cid)
            requested_chains = parsed_chains

        if self._storage is None:
            return ToolResult.error("Storage service not available")

        try:
            ligand_mode = "keeping ligands" if keep_ligands else "removing ligands"
            source_log = (
                "asymmetric unit"
                if assembly_mode == "asymmetric_unit"
                else f"assembly {assembly_id} ({assembly_mode})"
            )
            logger.info(f"Fetching PDB {pdb_id} {source_log} ({ligand_mode})")

            title, resolution = await self._get_entry_facts(pdb_id)

            async with httpx.AsyncClient(timeout=60.0) as client:
                raw_text, source_format = await _fetch_structure_text(
                    client, pdb_id, assembly_id, assembly_mode
                )

            logger.info(
                "Downloaded %d bytes (%s) for %s", len(raw_text), source_format, pdb_id
            )

            exp_method = _extract_experimental_method(raw_text, source_format)
            is_nmr = _is_nmr_method(exp_method)

            if source_format == "mmcif":
                parser: Any = MMCIFParser(QUIET=True, auth_chains=True)
            else:
                parser = PDBParser(QUIET=True)
            raw_structure = parser.get_structure(pdb_id, io.StringIO(raw_text))

            norm = _normalize_structure(
                raw_structure,
                pdb_id=pdb_id,
                assembly_id=assembly_id,
                assembly_mode=assembly_mode,
                is_nmr=is_nmr,
                requested_chains=requested_chains,
            )
            structure = norm.structure

            # Remove alternate conformations (altloc A, B, etc.) to keep only primary
            # This prevents "duplicate" atoms in visualization and analysis
            altlocs_removed = remove_alternate_conformations(structure)
            if altlocs_removed > 0:
                logger.info(
                    "Removed %d alternate conformations from %s", altlocs_removed, pdb_id
                )

            # Count waters, ligands, and atoms before cleaning and compute binding-site
            # centers on the normalized single-MODEL structure (deterministic chain order:
            # MODEL 1 chains first, unique 1-char chain IDs so keys never collide).
            water_count = 0
            ligand_count = 0
            ligand_names: list[str] = []
            ligand_binding_sites: dict[str, dict[str, Any]] = {}
            total_atoms_before = 0
            ordered_chains: list[str] = []

            model0 = structure[0]
            for chain in model0:
                ordered_chains.append(chain.id)
                for residue in chain:
                    total_atoms_before += len(residue)
                    resname = residue.get_resname().strip()
                    hetflag = residue.id[0]
                    resnum = residue.id[1]
                    icode = residue.id[2].strip() if len(residue.id) > 2 else ""
                    chain_id = chain.id

                    if resname in WATER_RESIDUES or hetflag == "W":
                        water_count += 1
                    elif hetflag.startswith("H_"):
                        ligand_count += 1
                        if resname not in COMMON_NON_DRUG_LIGANDS:
                            ligand_names.append(resname)
                            coords = [atom.coord for atom in residue]
                            if coords:
                                center = np.array(coords).mean(axis=0)
                                res_label = f"{resnum}{icode}" if icode else str(resnum)
                                lig_id = f"{resname}_{chain_id}_{res_label}"
                                ligand_binding_sites[lig_id] = {
                                    "name": resname,
                                    "chain": chain_id,
                                    "resnum": resnum,
                                    "center_x": round(float(center[0]), 2),
                                    "center_y": round(float(center[1]), 2),
                                    "center_z": round(float(center[2]), 2),
                                    "num_atoms": len(coords),
                                }

            if total_atoms_before == 0:
                return ToolResult.error(
                    f"Structure {pdb_id} contained no atoms after parsing ({source_format})."
                )

            selector = CleanForDockingSelect(
                keep_metals=keep_metals,
                keep_ligands=keep_ligands,
                keep_waters=keep_waters,
            )

            expected_atoms_after = sum(
                len(residue)
                for chain in model0
                for residue in chain
                if selector.accept_residue(residue)
            )
            if expected_atoms_after == 0:
                return ToolResult.error(
                    f"No atoms remained in {pdb_id} after cleaning "
                    f"(chains={ordered_chains}, keep_ligands={keep_ligands}, "
                    f"keep_waters={keep_waters}). Try selecting a protein chain "
                    f"or setting keep_ligands=true."
                )
            if expected_atoms_after > _MAX_PDB_ATOMS:
                avail_preview = ", ".join(norm.available_chains[:20])
                if len(norm.available_chains) > 20:
                    avail_preview += f", ... ({len(norm.available_chains)} total)"
                return ToolResult.error(
                    f"Structure {pdb_id} has {expected_atoms_after:,} atoms after cleaning, "
                    f"exceeding the {_MAX_PDB_ATOMS:,}-atom limit of legacy PDB format. "
                    f"Retry with chains=[...] or assembly_mode='first_model' to select "
                    f"a smaller subset (available chains: {avail_preview})."
                )

            # Write cleaned single-MODEL PDB in memory (no MODEL/ENDMDL wrappers)
            io_out = PDBIO()
            io_out.set_structure(structure)
            output_buffer = io.StringIO()
            try:
                io_out.save(output_buffer, selector)
            except PDBIOException as exc:
                return ToolResult.error(
                    f"Structure {pdb_id} exceeds legacy PDB format limits ({exc}). "
                    f"Retry with chains=[...] or assembly_mode='first_model' to select "
                    f"a compatible subset."
                )

            cleaned_content = output_buffer.getvalue()
            # PDBIO writes no headers, and the assembly file had no REMARK 2
            # to lose; put the resolution back so the file says how well its
            # waters are determined (crystal_waters reads it).
            if resolution is not None:
                cleaned_content = (
                    f"REMARK   2 RESOLUTION.  {resolution:6.2f} ANGSTROMS.\n"
                    + cleaned_content
                )

            # Re-parse cleaned PDB in memory to confirm valid PDB output and atom count
            structure_clean = PDBParser(QUIET=True).get_structure(
                f"{pdb_id}_clean", io.StringIO(cleaned_content)
            )
            total_atoms_after = sum(
                len(residue)
                for model in structure_clean
                for chain in model
                for residue in chain
            )

            unique_ligand_names = list(dict.fromkeys(ligand_names))

            # Store the cleaned structure
            metadata = {
                "pdb_id": pdb_id,
                "assembly_id": None if assembly_mode == "asymmetric_unit" else assembly_id,
                "assembly_mode": assembly_mode,
                "source_format": source_format,
                "models_in_source": norm.models_in_source,
                "models_kept": norm.models_kept,
                "was_flattened": norm.was_flattened,
                "is_nmr_ensemble": norm.is_nmr_ensemble,
                "chain_remapping": norm.chain_remapping,
                "requested_chains": requested_chains,
                "title": title[:200] if title else "",
                "resolution_a": resolution,
                "chains": ordered_chains,
                "water_molecules_removed": 0 if keep_waters else water_count,
                "water_molecules_kept": water_count if keep_waters else 0,
                "keep_waters": keep_waters,
                "keep_ligands": keep_ligands,
                "ligands_removed": 0 if keep_ligands else ligand_count,
                "ligands_kept": ligand_count if keep_ligands else 0,
                "ligand_names": unique_ligand_names,
                "ligand_binding_sites": ligand_binding_sites,  # Centers of mass for docking
                "atoms_before_cleaning": total_atoms_before,
                "atoms_after_cleaning": total_atoms_after,
            }

            reference = await self._storage.store(
                data_type="pdb",
                content=cleaned_content.encode("utf-8"),
                metadata=metadata,
                description=description,
            )

            mode_str = "holo (ligands kept)" if keep_ligands else "docking (ligands removed)"
            logger.info("Stored PDB %s as %s [%s]", pdb_id, reference, mode_str)

            source_description = (
                f"{pdb_id} (asymmetric unit)"
                if assembly_mode == "asymmetric_unit"
                else f"{pdb_id} (assembly {assembly_id})"
            )

            # Build response message
            message = format_storage_message(
                data_type="pdb",
                reference=reference,
                source_description=source_description,
                accepting_tools=["visualize_pdb", "vina_dock"],
            )

            mode_description = (
                "with ligands preserved (holo mode)"
                if keep_ligands
                else "for docking (ligands removed)"
            )

            detail_lines = [
                f"- PDB ID: {pdb_id}",
                (
                    "- Source: asymmetric unit (deposited coordinates)"
                    if assembly_mode == "asymmetric_unit"
                    else f"- Assembly: {assembly_id} (mode: {assembly_mode})"
                ),
            ]
            if source_format == "mmcif":
                detail_lines.append("- Source format: mmCIF (converted to PDB)")
            if title:
                detail_lines.append(
                    f"- Title: {title[:80]}{'...' if len(title) > 80 else ''}"
                )
            else:
                detail_lines.append("- Title: ")
            if resolution is not None:
                detail_lines.append(f"- Resolution: {resolution:.2f} A")

            # Report multi-MODEL flattening, remapping, NMR ensemble, or first_model truncation
            remap_parts = [
                f"MODEL {r['source_model']} chain {r['source_chain']} -> chain {r['chain']}"
                if r["source_model"] > 1
                else f"chain {r['source_chain']} -> chain {r['chain']}"
                for r in norm.chain_remapping
            ]
            if norm.was_flattened:
                remap_suffix = (
                    f" (chain remapping: {', '.join(remap_parts)})" if remap_parts else ""
                )
                detail_lines.append(
                    f"- Assembly models: {norm.models_in_source} crystallographic symmetry "
                    f"copies flattened into 1 model{remap_suffix}"
                )
                if requested_chains is None:
                    first_chain = ordered_chains[0] if ordered_chains else "A"
                    detail_lines.append(
                        f"- Tip: To keep only a single symmetry copy (e.g. monomer docking/MD), "
                        f"re-fetch with assembly_mode='first_model' or chains=['{first_chain}']."
                    )
            elif norm.is_nmr_ensemble and norm.models_in_source > 1:
                detail_lines.append(
                    f"- NMR ensemble: kept representative MODEL 1 of "
                    f"{norm.models_in_source} conformers (conformational states are never "
                    f"merged into chains)"
                )
            elif norm.models_in_source > 1 and assembly_mode == "first_model":
                omitted = norm.models_in_source - 1
                copy_word = "copy" if omitted == 1 else "copies"
                detail_lines.append(
                    f"- Assembly models: kept MODEL 1 of {norm.models_in_source} "
                    f"(omitted {omitted} symmetry {copy_word}; use assembly_mode='complete' "
                    f"for the full biological complex)"
                )
            elif norm.models_in_source > 1 and assembly_mode == "asymmetric_unit":
                detail_lines.append(
                    f"- Ensemble models: kept MODEL 1 of {norm.models_in_source} models "
                    f"in deposited asymmetric unit"
                )
            elif remap_parts:
                detail_lines.append(
                    f"- Chain ID remapping (PDB 1-char limit): {', '.join(remap_parts)}"
                )

            if requested_chains is not None:
                avail_display = ", ".join(norm.available_chains[:20])
                if len(norm.available_chains) > 20:
                    avail_display += f", ... ({len(norm.available_chains)} total)"
                detail_lines.append(
                    f"- Chain filter: kept {', '.join(ordered_chains)} "
                    f"(from available {avail_display})"
                )

            detail_lines.append(f"- Chains: {', '.join(ordered_chains)}")
            if keep_waters:
                detail_lines.append(
                    f"- Water molecules KEPT: {water_count} (not for docking as-is; "
                    f"choose waters with prepare_receptor)"
                )
            else:
                detail_lines.append(f"- Water molecules removed: {water_count}")

            message += f"\n\nStructure details ({mode_description}):\n" + "\n".join(detail_lines) + "\n"

            if keep_ligands:
                if unique_ligand_names:
                    message += f"- Ligands KEPT: {', '.join(unique_ligand_names)}\n"
                message += f"- Atoms after cleaning: {total_atoms_after:,} (protein + ligands)"

                if ligand_binding_sites:
                    message += "\n\n" + "=" * 50
                    message += "\n**NATIVE LIGAND LOCATIONS (for reference)**"
                    message += "\n" + "=" * 50
                    message += "\nLigand center-of-mass coordinates:\n"

                    for _lig_id, info in ligand_binding_sites.items():
                        message += (
                            f"\n{info['name']} (chain {info['chain']}, residue {info['resnum']}):\n"
                            f"  center: ({info['center_x']}, {info['center_y']}, {info['center_z']})\n"
                            f"  atoms: {info['num_atoms']}\n"
                        )

                    message += (
                        "\n**NOTE:** To dock new ligands to this structure, fetch it again "
                        "with keep_ligands=false to remove native ligands and get binding "
                        "site coordinates for vina_dock."
                    )
            else:
                if unique_ligand_names:
                    message += f"- Ligands REMOVED: {', '.join(unique_ligand_names)}\n"
                message += f"- Atoms after cleaning: {total_atoms_after:,} (protein only)"

                if ligand_binding_sites:
                    message += "\n\n" + "=" * 50
                    message += "\n**BINDING SITE COORDINATES FOR DOCKING**"
                    message += "\n" + "=" * 50
                    message += "\nUse these EXACT values in vina_dock:\n"

                    for _lig_id, info in ligand_binding_sites.items():
                        message += (
                            f"\n{info['name']} binding site (chain {info['chain']}, residue {info['resnum']}):\n"
                            f"  center_x = {info['center_x']}\n"
                            f"  center_y = {info['center_y']}\n"
                            f"  center_z = {info['center_z']}\n"
                        )

                    first_site = list(ligand_binding_sites.values())[0]
                    if len(ligand_binding_sites) > 1:
                        site_chains = {info["chain"] for info in ligand_binding_sites.values()}
                        if len(site_chains) > 1:
                            message += (
                                f"\nNote: {len(ligand_binding_sites)} binding-site copies are "
                                f"present across {len(site_chains)} chains; chain "
                                f"{first_site['chain']} (MODEL 1 primary site) is selected "
                                f"as recommended below.\n"
                            )
                        else:
                            message += (
                                f"\nNote: {len(ligand_binding_sites)} binding sites are present "
                                f"on chain {first_site['chain']}; {first_site['name']} "
                                f"(residue {first_site['resnum']}) is selected as recommended below.\n"
                            )
                    message += (
                        f"\n**RECOMMENDED:** For vina_dock, use the {first_site['name']} "
                        f"(chain {first_site['chain']}) binding site:\n"
                        f"  vina_dock(..., center_x={first_site['center_x']}, "
                        f"center_y={first_site['center_y']}, center_z={first_site['center_z']})"
                    )

            return ToolResult.data_reference(
                reference=reference,
                data_type="pdb",
                message=message,
                metadata=metadata,
            )

        except FileNotFoundError as exc:
            return ToolResult.error(str(exc))
        except StructureNormalizationError as exc:
            return ToolResult.error(str(exc))
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching PDB {pdb_id}: {e}")
            return ToolResult.error(
                f"Failed to download PDB {pdb_id}: HTTP {e.response.status_code}"
            )
        except Exception as e:
            logger.exception(f"Failed to fetch and clean PDB {pdb_id}")
            return ToolResult.error(f"Failed to fetch and clean PDB: {str(e)}")
