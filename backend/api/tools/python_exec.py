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

"""Python execution tool for molecular analysis.

This tool enables the LLM agent to execute Python code in a sandboxed
environment with access to scientific libraries (numpy, scipy, rdkit)
and selection data from structure queries.

Supports the Aevom data store integration, allowing code to load stored
molecular data (PDB, SDF, selections) via the pre-loaded `aevom` client.
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx
from opentelemetry import trace

from api.references import REFERENCE_PATTERN
from api.sandbox import get_session_manager
from api.sandbox.openshell_manager import (
    SandboxUnavailableError,
    get_openshell_manager,
    openshell_enabled,
)
from api.selections import get_latest_selection, get_latest_nonempty_selection
from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

# How the OpenShell sandbox reports a blocked operation. A direct socket
# connect fails with a bare EACCES (the workload has no route except the
# policy proxy); the proxy answers a denied request or CONNECT with a 403
# naming the reason; Landlock fails a write with EACCES and the path.
_NETWORK_DENIAL = re.compile(
    r"\[Errno 13\] Permission denied(?!:)|Tunnel connection failed: 403"
    r"|policy_denied|ssrf_denied|X-OpenShell-Policy"
)
_FILESYSTEM_DENIAL = re.compile(r"\[Errno 13\] Permission denied: '")

SANDBOX_NETWORK_NOTE = (
    "\n\n[The sandbox policy blocked a network request. python_execute has zero "
    "external internet egress and can reach only the Aevom backend through the "
    "aevom client (including aevom.search_pubchem / download_pubchem_sdf / "
    "lookup_ccd_code). Use the dedicated tools for other services.]"
)
SANDBOX_FILESYSTEM_NOTE = (
    "\n\n[The sandbox policy blocked a filesystem write. Only /tmp and the "
    "working directory are writable; use aevom.store() to keep results.]"
)


def sandbox_denial_note(text: str) -> str:
    """Explain an OpenShell policy denial found in execution output, if any."""
    notes = ""
    if _NETWORK_DENIAL.search(text):
        notes += SANDBOX_NETWORK_NOTE
    if _FILESYSTEM_DENIAL.search(text):
        notes += SANDBOX_FILESYSTEM_NOTE
    return notes

# Data references in code: pdb_abc12345, annotated_cif_919e0b2e, or
# sdf_abc12345:3 for one record of an SDF.
DATA_REF_PATTERN = REFERENCE_PATTERN

# Execution budgets, in seconds. The default covers descriptor panels and
# similarity matrices over a few hundred molecules; the ceiling leaves room for
# the expensive-but-bounded work the agent does reach for, such as an MCS over a
# congeneric series or a clustering of an enumerated library, which routinely
# ran past the old 10s default. Training rollouts get longer still because a
# timeout there is a wasted episode rather than a retryable turn. All three must
# stay at or below the pyexec service's own ceiling, which rejects anything
# higher outright.
DEFAULT_TIMEOUT_SECONDS = 30
MAX_TIMEOUT_SECONDS = 120
TRAINING_MAX_TIMEOUT_SECONDS = 180

# Upper bound on how many of a session's artifacts are auto-granted to the
# sandbox (newest first). Sessions are normally far smaller than this; the cap
# only exists so a pathological session can't build an unbounded allow-list.
MAX_SESSION_REFS = 500

# Patterns that indicate a line of sandbox output is an error message.
# Used by _output_indicates_failure() to detect cases where the sandbox
# reported success (no uncaught exception) but the code's try/except blocks
# caught and printed errors -- meaning the code did not achieve its goal.
_ERROR_LINE_PATTERNS = [
    re.compile(r"^error[:\s]", re.IGNORECASE),
    re.compile(r"^failed to ", re.IGNORECASE),
    re.compile(r"connection refused", re.IGNORECASE),
    re.compile(r"not defined", re.IGNORECASE),
    re.compile(r"has no attribute", re.IGNORECASE),
    re.compile(r"not found", re.IGNORECASE),
    re.compile(r"^traceback ", re.IGNORECASE),
    re.compile(r"not accessible in this session", re.IGNORECASE),
    re.compile(r"did not match C\+\+ signature", re.IGNORECASE),
]


def _output_indicates_failure(output: str) -> bool:
    """Check if sandbox output consists entirely of error messages.

    When the LLM writes code with try/except that catches errors and prints
    them, the sandbox reports success=True (no uncaught exception) but the
    output is all error messages. This heuristic detects that pattern.

    Only triggers when >=50% of *top-level* lines match error patterns AND
    there is no substantive non-error output, so legitimate code that prints
    some diagnostic errors alongside real results is not affected.

    Indented lines (e.g. traceback continuations, function signatures) are
    treated as continuations of the preceding line and excluded from the
    ratio calculation.
    """
    raw_lines = output.strip().splitlines()
    if not raw_lines:
        return False

    # Separate top-level lines from indented continuations.
    top_level = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if line[0] in (" ", "\t"):
            continue  # indented continuation — skip for ratio
        top_level.append(stripped)

    if not top_level:
        return False

    error_count = sum(
        1 for line in top_level
        if any(p.search(line) for p in _ERROR_LINE_PATTERNS)
    )
    return error_count > 0 and error_count >= len(top_level) * 0.5


# A molecule written out as a string literal rather than produced by a program.
# Deliberately crude: the backend image has no RDKit, so this recognises the
# shape of a structure, not a valid one -- which is the point, since the ones
# that matter most are the invalid ones.
_STRUCTURE_LITERAL = re.compile(r"""['"]([^'"\n]{12,})['"]""")

# Outside square brackets SMILES admits only the organic subset, so a literal
# containing any other letter is a path, a reference or a column name rather
# than a structure. H is admitted even though a bare H is never valid SMILES:
# writing one is the commonest way these strings are broken, and a detector
# that discards the broken ones would be blind to what it exists to find.
_ORGANIC_SUBSET_CHARS = frozenset("BCNOPSFIlrbcnopsH")
_STRUCTURE_PUNCTUATION = frozenset("0123456789()=#-+\\/@.%*$:~[]")

# At or above this many structures in one block, the code is writing out a
# series rather than naming a starting point, and the response says so. Five,
# measured: across 2113 sandbox calls in 90 benchmark runs it fires on 17% of
# them while covering 77% of every structure written out by hand. Three would
# cover 84% but fire on 22%, which is close enough to always that it would stop
# being read.
HANDWRITTEN_STRUCTURES = 5


def _handwritten_structures(code: str) -> int:
    """How many string literals in *code* look like molecules."""
    found = 0
    for literal in _STRUCTURE_LITERAL.findall(code):
        # A ring closure or a branch. Without one of these it is a word.
        if not any(c.isdigit() or c == "(" for c in literal):
            continue
        depth = 0
        for character in literal:
            if character == "[":
                depth += 1
            elif character == "]":
                depth = max(0, depth - 1)
            elif depth == 0 and (
                character not in _ORGANIC_SUBSET_CHARS
                and character not in _STRUCTURE_PUNCTUATION
            ):
                break
        else:
            found += 1
    return found


# The always-sent half of the description: what the sandbox allows, the
# mistakes it punishes, and the helpers by name. The worked examples live in
# the python-sandbox skill, so the ~3k tokens they cost are paid only by a
# turn that reads them rather than by every call of every session.
_DESCRIPTION = """Execute Python code in a secure sandbox for computation and analysis.

**Do NOT use python_execute for these — use the dedicated tools instead:**
- Searching PubChem → search_pubchem
- Getting molecular properties → get_pubchem_properties
- Downloading SDF structures → download_pubchem_sdf
- Looking up CCD codes → lookup_ccd_code
- Visualizing SDF molecules → visualize_sdf

**Use this tool when you need to:**
- Compute distances between atoms
- Calculate angles or dihedral angles
- Analyze geometric relationships in a selection
- Perform statistical analysis on atom properties
- Run custom calculations on coordinates
- Load and analyze stored molecular data (PDB, SDF, sequences)
- RDKit fragment analysis or custom cheminformatics

**Available in the execution environment:**
- `numpy` (also as `np`) - array operations, linear algebra
- `pandas` (via import) - DataFrame analysis (`aevom.load_df(ref)` / `aevom.store_csv(df)`)
- `math` - mathematical functions
- `scipy` (via import) - scientific computing
- `rdkit` (via import) - molecular analysis
- `Bio` (BioPython, via import) - PDB parsing, sequences, neighbour search
- `biotite` (via import) - fast structure parsing, superimposition, SASA
- `openbabel` (via import) - format conversion, protonation, partial charges
- `sklearn` (via import) - clustering, PCA, regression over descriptors
- `safe` (via import) - SAFE fragment notation (`safe.encode` / `safe.decode`)
- `mdtraj` (via import) - MD trajectory analysis: RDF, RMSD, RMSF, DSSP, H-bonds
- `matplotlib.pyplot` (via import) - plots, shown with `aevom.show_figure`
- `aevom` - client for loading/storing data, PubChem search, and visualization

Each of these has a skill with worked examples; call `load_skill` when you need
more than a one-liner.

**MD trajectories and plots** (call `load_skill("molecular-dynamics")` first for
worked examples): `job_status` lists an MD job's chunk and topology references.
`aevom.load_trajectory(trajectory_refs=[...], topology_ref="pdb_...",
selection="water and name O", stride=10)` returns an MDTraj `Trajectory` (nm,
ps, periodic box included) holding only the selected atoms, renumbered from 0;
`aevom.iter_trajectory(...)` takes the same arguments and yields one chunk at a
time. Never pass a reference string to `md.load`, and build atom pairs with
`t.topology.select_pairs(a, b)`, not Python loops (a million pairs is already
slow). Draw with matplotlib, then `aevom.show_figure(fig, caption=...)` returns a
markdown image line: put it in your reply, as is, and the plot shows in the chat.

**Exploring an unfamiliar object:** `dir(obj)`, `help(obj)` and
`inspect.signature(fn)` work, as do `obj.__doc__`, `obj.__name__` and
`type(x).__name__`. Start with `help(aevom)` for the client's helpers.

**NOT AVAILABLE (no network access):**
- requests, urllib.request, http.client, socket, os, subprocess, sys
- sklearn.datasets (downloads and reads files; everything else in sklearn works)
- biotite.database (fetches from RCSB/UniProt) and biotite.application (runs
  external programs); the rest of biotite works
- PLIP is not installed here — use the `plip_interactions` tool

**There are no files in the sandbox.** `open()` is rejected, so every library
must be driven from strings: load with `aevom.load_pdb(ref)`, then hand the text
to `openbabel`'s `ReadString`, or wrap it in `io.StringIO` for BioPython and
biotite. Path-based readers have nothing to point at.

**Parsing structures with biotite — pass `model=1`.**
`PDBFile.get_structure()` (and the pdbx/mmCIF equivalent) returns an
`AtomArrayStack` — one entry per model — *even for a single-model file*, so an
atom-length boolean mask indexes the wrong axis and raises
`IndexError: boolean index did not match indexed array along axis 0; size of
axis is 1`. Ask for a flat `AtomArray` with `model=1`, and request the B-factor
column (this is where `openfold3`/`boltz2` put per-residue pLDDT) explicitly —
it is dropped otherwise:
```python
arr = pdb.PDBFile.read(io.StringIO(aevom.load_pdb(ref))).get_structure(
    model=1, extra_fields=["b_factor"])   # AtomArray, with arr.b_factor
```

**In-place item and slice assignment works on `list`, `dict`, `set`, NumPy
arrays, pandas DataFrames/Series, and scientific parameter objects.** Idioms
like `df["score"] = ...`, `arr[mask] = 0`, `counts[k] += 1`, and
`params = AllChem.ETKDGv3(); params.randomSeed = 42` are all allowed. Only
mutating modules, builtins, `aevom`, or augmented attribute assignment
(`obj.attr += 1`) remains blocked.

**`aevom` helpers** -- `help(aevom)` shows their signatures; worked examples for
every one are in the `python-sandbox` skill.
- Read: `aevom.load(ref)`, `load_json(ref)`, `load_df(ref)` (CSV/TSV/JSON
  DataFrame), `load_table(ref)`, `load_pdb`, `load_pdb_structure(ref)` (PDB or
  mmCIF), `load_coords` (PDB/mmCIF/SDF numpy), `load_rdkit_mol`,
  `load_sdf_records(ref)` (yields `(ref:N, mol)` per record; never split an SDF
  on `$$$$` by hand), `load_array`, `load_safe`, `load_selection`,
  `three_to_one(resname)`. `aevom.allowed_refs` lists every stored reference.
- Write: `store_json(obj)`, `store_csv(df_or_rows)`, `store_sdf`,
  `store_smiles`, `store_pdb`, `store_safe`, `store_array`,
  `store_selection(pdb_ref, [56, "100-120"], chain="A", name=...)`, and
  `store(data_type, content)` return refs; `mol_to_sdf`, `canonical_smiles`.
- Programmatic 3D vision (how you "see" structures; returns compact ~3-4 KB
  dicts — print them or check `.keys()`, never guess key names):
  - `inspect_pose(complex_ref, ligand_chain=..., ligand_sdf_ref=...)`: keys
    `flags`, `smiles`, `complementarity`, `polar_summary`,
    `unsatisfied_buried_polar` (`ligand`, `newly_buried_protein`),
    `polar_interactions`, `mismatches_and_repulsions`, `protein_clashes`,
    `internal_geometry`, `cofactors_and_solvent`.
  - `pocket_profile(pdb_or_mmcif_ref, center_or_ligand_ref=..., radius=6.0)`:
    keys `lining_residues`, `polar_anchors`, `hydrophobic_patches`,
    `metals_and_cofactors`, `pocket_waters`, `open_directions`.
  - `corridor_residues(pdb_ref, point_a, point_b)`: keys
    `min_clearance_angstrom`, `steric_walls`, `polar_opportunities`,
    `hydrophobic_lining`.
  - `pose_drift(complex_ref, reference_refs=..., pocket_ref=...)`: keys
    `poses`, `consensus` (CA-aligned fragment/MCS RMSD & multi-pose spread;
    pass a list of >=2 poses or `reference_refs=[...]`).
- Chemistry: `mol_from_smiles`, then `embed_mol_3d(mol)` for 3D coordinates --
  use it rather than `AllChem.EmbedMolecule`: it retries with ETKDGv3, and if it
  fails the geometry is impossible, so say so rather than passing 2D
  coordinates off as 3D. `describe_molecule(smiles)` (formula, groups, rings,
  instability: read the graph, not the string), `aevom.sa_score(smiles)`
  (synthetic accessibility, 1 easy to 10 hard; the scorer is unreachable
  without this helper), `safe_from_smiles` (falls back to other slicers, and to
  the canonical SMILES only if nothing fragments), `smiles_from_safe`,
  `scaffold_to_safe(smiles, min, max)` (raises when there is no attachment
  point rather than letting GenMol echo the input), `probe_grid(pdb_ref,
  center=...)` (the arrays behind the `probe_grid` tool), and
  `constrained_pose(fragment_refs, candidates, pocket_ref=...)`.
- Ligands in structures: `aevom.ligand_from_pdb(pdb_ref, "LIG", chain=..., resnum=...)`
  returns an MD-ready `sdf_ref` and a report (formula, charge, stereocentres,
  altlocs, and an `atoms` table keyed by PDB atom name). Never read a ligand with
  `Chem.MolFromPDBBlock(..., sanitize=True)`: a PDB has no bond orders, so it
  saturates every ring and invents hydrogens -- a molecule that sanitizes and is
  the wrong one. A refusal raises `aevom.LigandNotPreparedError` with `.status`
  saying what to ask the user for.
- Analogues: `aevom.enumerate_analogs(lead, similarity_min=0.7, r_groups=[...])`
  returns every single-edit analogue with the similarity bound enforced per
  product. Enumerate, filter with RDKit here, then score **a couple of hundred
  survivors** in ONE batched `admet_predict` call; hand-writing a few analogues
  is how property-optimisation tasks are lost. For a full descriptor-and-alerts
  panel over a list of molecules prefer the `molecule_gates` tool.
- Lookups and display: `search_pubchem(name)`, `get_pubchem_properties(cid)`,
  `download_pubchem_sdf(cid)` (returns a reference), `lookup_ccd_code(name)`
  (for openfold3 ligands), `visualize(mol_or_sdf, label=...)`.

**The `selection` variable** (set when `selection_ref` is passed) is a dict with
`atoms` -- each with `name`, `element`, `coords` (a list, so unhashable: key on
residue fields instead) and `residue` (label `seqNumber`/`chainId`, author
`authSeqNumber`/`authChainId`, `name`, `entityType`) -- plus `atom_count`,
`residue_count`, `provenance` ("user" for the person's own picks) and helpers
`selection.residues()` and `selection.residue_numbers(chain)`.

**To return a result**, assign it to a variable named `result`:
```python
import numpy as np
coords = np.array([a['coords'] for a in selection['atoms']])
result = {"center_of_mass": coords.mean(axis=0).tolist()}
```

**Output is captured via print statements.** The final output includes both
printed text and the `result` variable if set.
"""

_SANDBOX_SKILL = "python-sandbox"


def _sandbox_reference() -> str:
    """The python-sandbox skill's body, for profiles that cannot load it."""
    from api.skills.registry import _DEFAULT_SKILLS_DIR

    path = Path(os.environ.get("AEVOM_SKILLS_DIR", str(_DEFAULT_SKILLS_DIR)))
    try:
        text = (path / _SANDBOX_SKILL / "SKILL.md").read_text()
    except OSError:
        return ""
    if text.startswith("---"):
        text = text.split("---", 2)[-1]
    return text.strip()


def python_execute_description() -> str:
    """The tool description, with the worked examples only where they are needed.

    A profile that withholds ``load_skill`` -- a benchmark harness with a fixed
    tool set -- cannot reach the skill, so it gets the examples inline, as
    every profile did before they moved.
    """
    from api.tools.registry import ToolFilter

    if ToolFilter().permits("load_skill"):
        return (
            f"{_DESCRIPTION}\nWorked examples for all of the above: "
            f'load_skill(skill_id="{_SANDBOX_SKILL}").'
        )
    reference = _sandbox_reference()
    return f"{_DESCRIPTION}\n{reference}" if reference else _DESCRIPTION


class PythonExecuteTool(ContainerTool):
    """Execute Python code to analyze molecular selection data.

    This tool runs Python code in a secure sandbox with:
    - numpy (as np)
    - scipy (via import)
    - rdkit (via import)
    - math (pre-loaded)
    - Selection data injected as 'selection' variable

    Use this for computing distances, angles, properties, and
    other analysis that requires custom calculations.
    """

    @property
    def name(self) -> str:
        return "python_execute"

    @property
    def summary_template(self) -> str:
        return "Executing Python analysis code..."

    @property
    def service_url(self) -> str:
        """URL of the PyExec service container."""
        return os.environ.get("PYEXEC_SERVICE_URL", "http://pyexec:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        """This tool retrieves selection data from storage."""
        return DataIOCategory.INPUT_RETRIEVES

    @property
    def is_async(self) -> bool:
        """Code execution has a timeout but is generally fast."""
        return False

    @property
    def max_response_tokens(self) -> int:
        """Room for a table of candidates, but not for a coordinate dump.

        Sandbox output is arbitrary by nature -- a single ``print`` of an array
        can run to hundreds of kilobytes -- so this stays below
        DEFAULT_MAX_RESPONSE_TOKENS, the rule for tools whose output is not
        bounded by their input. It is well above the previous 800, which was
        smaller than a legitimate answer for the analog-enumeration work this
        tool does: fifty molecules with their descriptors was being truncated
        mid-table, and the model does not reliably follow the pointer to the
        stored overflow.

        For a panel too big to fit, prefer ``molecule_gates`` -- it writes a CSV
        artifact instead of returning the rows inline.
        """
        return 1800

    def get_schema(self) -> dict[str, Any]:
        """Get OpenAI-compatible function schema."""
        return {
            "type": "function",
            "function": {
                "name": "python_execute",
                "description": python_execute_description(),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python code to execute. Use print() for output and assign to 'result' for structured return values.",
                        },
                        "selection_ref": {
                            "type": "string",
                            "description": "Reference to selection data (e.g., 'selection_abc12345') from [SELECTION STATE]. ALWAYS pass this when your code uses the `selection` variable — check [SELECTION STATE] for available references. Auto-injection from the latest selection is a fallback only and may pick the wrong selection.",
                        },
                        "data_refs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional and usually unnecessary. The sandbox is automatically granted access to EVERY artifact stored in the current session, so `aevom.load('pdb_abc12345')` works for any stored ref without listing it here. You can also enumerate your storage from inside the code via `aevom.allowed_refs` (a set of every stored reference). Only pass this to force access to a specific ref.",
                        },
                        "timeout_seconds": {
                            "type": "integer",
                            "description": (
                                f"Maximum execution time in seconds "
                                f"(1-{MAX_TIMEOUT_SECONDS}, default: "
                                f"{DEFAULT_TIMEOUT_SECONDS}). Raise it for an "
                                f"MCS over many molecules or clustering a large "
                                f"library."
                            ),
                        },
                    },
                    "required": ["code"],
                },
            },
        }

    def _detect_refs_in_code(self, code: str) -> set[str]:
        """Detect data references in Python code.

        Scans the code for patterns like 'pdb_abc12345', 'sdf_xyz789ab', etc.

        Args:
            code: Python code string.

        Returns:
            Set of detected reference IDs.
        """
        matches = DATA_REF_PATTERN.findall(code)
        return set(matches)

    async def _validate_refs(self, refs: set[str]) -> set[str]:
        """Validate that references exist in storage.

        Args:
            refs: Set of reference IDs to validate.

        Returns:
            Set of valid (existing) references.
        """
        if not self._storage or not refs:
            return set()

        valid_refs = set()
        for ref in refs:
            try:
                if await self._storage.exists(ref):
                    valid_refs.add(ref)
                else:
                    logger.warning(f"Reference not found in storage: {ref}")
            except Exception as e:
                logger.warning(f"Error checking reference {ref}: {e}")

        return valid_refs

    async def _list_session_refs(self, session_id: str | None) -> set[str]:
        """Return every artifact reference stored under ``session_id``.

        Used to scope the sandbox to the whole session's storage so
        ``aevom.load()`` works for any stored ref and ``aevom.allowed_refs``
        enumerates it. Returns an empty set (never raises) when storage is
        unavailable, the session is unknown, or the listing fails, so a listing
        problem degrades to the old narrow-scope behaviour rather than breaking
        execution. Capped at ``MAX_SESSION_REFS`` newest artifacts.
        """
        if not self._storage or not session_id:
            return set()
        try:
            # SessionScopedStorage filters by its own session and takes no
            # session_id argument; the guard above keeps an unscoped service out.
            artifacts = await self._storage.list_artifacts(limit=MAX_SESSION_REFS)
        except Exception as e:
            logger.warning(f"Failed to list session refs for sandbox scope: {e}")
            return set()
        refs = {a["reference"] for a in artifacts if a.get("reference")}
        if len(refs) >= MAX_SESSION_REFS:
            logger.warning(
                "Session %s has >= %d artifacts; sandbox scope capped to the "
                "newest %d. Older refs remain loadable only if named explicitly.",
                session_id, MAX_SESSION_REFS, MAX_SESSION_REFS,
            )
        return refs

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute Python code in the sandbox.

        Args:
            arguments: Dict containing 'code', optional 'selection_ref',
                      'data_refs', and 'timeout_seconds'.

        Returns:
            ToolResult with execution output or error.
        """
        code = arguments.get("code", "")
        selection_ref = arguments.get("selection_ref")
        if isinstance(selection_ref, str) and selection_ref.strip().lower() in ("", "none", "null"):
            selection_ref = None
        data_refs = arguments.get("data_refs", [])
        timeout_seconds = arguments.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)

        if not code or not code.strip():
            return ToolResult.error("Python code is required")

        is_training = os.environ.get("AEVOM_TRAINING_RUN_ID") is not None
        max_timeout = TRAINING_MAX_TIMEOUT_SECONDS if is_training else MAX_TIMEOUT_SECONDS
        timeout_seconds = max(1, min(max_timeout, int(timeout_seconds)))

        # Build execution context
        context = {}

        # Auto-inject latest non-empty selection if code uses 'selection' but no ref provided
        # We specifically use get_latest_nonempty_selection() to avoid injecting empty
        # selections that would cause errors like "IndexError: invalid index to scalar"
        # Determine session_id for selection lookup
        _sel_session_id = getattr(self._storage, "session_id", None) or "default"
        if not selection_ref and "selection" in code:
            from api.redis import get_redis as _get_redis
            _redis = await _get_redis()
            latest = await get_latest_nonempty_selection(_redis, _sel_session_id)
            if latest:
                selection_ref = latest.reference
                logger.info(
                    f"Auto-injecting latest non-empty selection: {selection_ref} "
                    f"({latest.atom_count} atoms, {latest.residue_count} residues)"
                )
            else:
                # Check if there was a selection but it was empty
                any_selection = await get_latest_selection(_redis, _sel_session_id)
                if any_selection:
                    logger.warning(
                        f"Latest selection {any_selection.reference} is empty "
                        f"(0 atoms), not auto-injecting. Code may fail if it "
                        f"expects 'selection' variable."
                    )

        # Retrieve selection data if reference provided (or auto-injected)
        if selection_ref:
            if not self._storage:
                return ToolResult.error(
                    "Storage service not available - cannot retrieve selection data"
                )

            try:
                selection_data = await self._storage.retrieve(selection_ref)
                context["selection"] = json.loads(selection_data.decode("utf-8"))
                logger.info(
                    f"Retrieved selection data: {selection_ref} "
                    f"({context['selection'].get('atom_count', 0)} atoms)"
                )
            except Exception as e:
                logger.warning(f"Failed to retrieve selection {selection_ref}: {e}")
                return ToolResult.error(
                    f"Failed to retrieve selection data '{selection_ref}': {e}"
                )

        # Collect all data references for sandbox context
        # 1. From explicit data_refs parameter
        all_refs = set(data_refs) if data_refs else set()

        # 2. Auto-detect refs in code (if aevom is used)
        if "aevom" in code:
            detected_refs = self._detect_refs_in_code(code)
            all_refs.update(detected_refs)
            if detected_refs:
                logger.info(f"Auto-detected data references in code: {detected_refs}")

        # 3. Include selection_ref if provided
        if selection_ref:
            all_refs.add(selection_ref)

        # Build sandbox context for aevom client
        # We need a sandbox context when:
        # 1. Code uses 'aevom' (for visualization, storage, RDKit operations)
        # 2. Code has data refs to access
        sandbox_context = None
        needs_aevom = "aevom" in code

        if (needs_aevom or all_refs) and self._storage:
            # Validate any explicitly-named / code-detected refs.
            valid_refs = await self._validate_refs(all_refs) if all_refs else set()

            # Get client session_id if storage is session-scoped
            # This enables sandbox-stored artifacts to appear in the client's storage strip
            client_session_id = getattr(self._storage, "session_id", None)

            # Grant the sandbox access to *every* artifact in this session, not
            # just the refs that happen to appear literally in the code. The old
            # behaviour (regex-detect refs in the code + explicit data_refs) meant
            # `aevom.load(ref)` raised AccessDeniedError for any ref the model did
            # not spell out verbatim, and there was no way to *enumerate* storage
            # from inside the sandbox at all -- the model had to copy refs out of
            # the [STORAGE STATE] prompt block by hand. Listing the session here
            # makes `aevom.load(any_session_ref)` just work and makes
            # `aevom.allowed_refs` a usable inventory. Refs come straight from the
            # session listing so they are known to exist -- no per-ref exists()
            # round-trip needed. Access stays scoped to this session: a ref from
            # another session is still denied, both here and server-side in the
            # sandbox data route.
            session_refs = await self._list_session_refs(client_session_id)
            valid_refs |= session_refs

            # Create sandbox session - always create if aevom is used
            session_manager = get_session_manager()
            session = await session_manager.create_session(
                allowed_refs=valid_refs,
                ttl_minutes=None,  # No expiry for simplicity
                client_session_id=client_session_id,
            )

            # Get backend URL for pyexec to call back
            # The pyexec container accesses backend via docker network
            backend_url = os.environ.get("SANDBOX_BACKEND_URL", "http://backend:8000")

            sandbox_context = {
                "session_token": session.id,
                "backend_url": backend_url,
                "allowed_refs": list(valid_refs),
            }

            logger.info(
                f"Created sandbox session {session.id[:8]}... "
                f"with {len(valid_refs)} allowed refs "
                f"({len(session_refs)} from session listing, aevom needed: "
                f"{needs_aevom}, client_session: "
                f"{client_session_id[:8] if client_session_id else None}...)"
            )

        # Track the session for later cleanup/visualization retrieval
        session_token = (
            sandbox_context.get("session_token") if sandbox_context else None
        )

        # Under OpenShell each chat session has its own sandbox. There is no
        # fallback to the shared pyexec service: if the sandbox is unavailable
        # the call fails rather than running ungoverned.
        governed = openshell_enabled()
        chat_session_id = getattr(self._storage, "session_id", None) or "default"
        endpoint = None
        route: dict[str, Any] = {}
        if governed:
            try:
                endpoint = await get_openshell_manager().get_endpoint(chat_session_id)
            except SandboxUnavailableError as e:
                return ToolResult.error(f"Python sandbox unavailable: {e}")
            except Exception as e:
                logger.exception("Could not resolve the OpenShell sandbox")
                return ToolResult.error(f"Python sandbox unavailable: {e}")
            tool_span = trace.get_current_span()
            tool_span.set_attribute("sandbox.name", endpoint.name)
            tool_span.set_attribute("sandbox.wait_ms", round(endpoint.wait_ms, 1))
            tool_span.set_attribute("sandbox.cold_start", endpoint.cold_start)
            route = {
                "base_url": endpoint.base_url,
                "headers": endpoint.headers,
                "client_kwargs": endpoint.httpx_kwargs,
            }

        try:
            # Build request to pyexec service
            request_data = {
                "code": code,
                "context": context,
                "timeout_seconds": timeout_seconds,
            }

            # Add sandbox context if we have refs to access
            if sandbox_context:
                request_data["sandbox_context"] = sandbox_context

            _stale_status_codes = frozenset({404, 412, 502, 503})
            try:
                response = await self._call_service(
                    endpoint="/execute",
                    method="POST",
                    json_data=request_data,
                    timeout=float(timeout_seconds + 10),
                    retries=2 if is_training else 0,
                    **route,
                )
            except (httpx.HTTPStatusError, httpx.ConnectError) as exc:
                is_stale_http = (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response is not None
                    and exc.response.status_code in _stale_status_codes
                )
                is_connect_err = isinstance(exc, httpx.ConnectError)
                if not (governed and endpoint is not None and (is_stale_http or is_connect_err)):
                    raise
                reason = (
                    f"HTTP {exc.response.status_code}"
                    if is_stale_http
                    else type(exc).__name__
                )
                old_name = endpoint.name
                logger.warning(
                    "OpenShell sandbox %s for session %s failed with %s; evicting and retrying on a fresh sandbox",
                    old_name,
                    chat_session_id,
                    reason,
                )
                manager = get_openshell_manager()
                await manager.evict_session_sandbox(chat_session_id, old_name, reason=reason)
                try:
                    endpoint = await manager.get_endpoint(chat_session_id)
                except SandboxUnavailableError as e:
                    return ToolResult.error(
                        f"Python sandbox failed ({reason}) and replacement unavailable: {e}"
                    )
                tool_span = trace.get_current_span()
                tool_span.set_attribute("sandbox.reclaimed", True)
                tool_span.set_attribute("sandbox.reclaimed_from", old_name)
                tool_span.set_attribute("sandbox.retry_reason", reason)
                tool_span.set_attribute("sandbox.name", endpoint.name)
                tool_span.set_attribute("sandbox.wait_ms", round(endpoint.wait_ms, 1))
                tool_span.set_attribute("sandbox.cold_start", endpoint.cold_start)
                route = {
                    "base_url": endpoint.base_url,
                    "headers": endpoint.headers,
                    "client_kwargs": endpoint.httpx_kwargs,
                }
                response = await self._call_service(
                    endpoint="/execute",
                    method="POST",
                    json_data=request_data,
                    timeout=float(timeout_seconds + 10),
                    retries=2 if is_training else 0,
                    **route,
                )

            success = response.get("success", False)
            output = response.get("output", "")
            error = response.get("error")
            result_value = response.get("result")

            # Check for pending visualization events from the session
            visualization_events = []
            if session_token:
                try:
                    visualization_events = await session_manager.get_and_clear_visualization_events(session_token)
                    if visualization_events:
                        logger.info(
                            f"Retrieved {len(visualization_events)} visualization events "
                            f"from session {session_token[:8]}..."
                        )
                except Exception as e:
                    logger.warning(f"Failed to retrieve visualization events: {e}")

            if success:
                # Heuristic: if pyexec reports success but the output consists
                # entirely of error messages (common when code uses try/except
                # to catch and print errors), treat as a failure.
                if output and not result_value and _output_indicates_failure(output):
                    return ToolResult.error(
                        f"Code ran but produced only errors:\n{output}"
                        + (sandbox_denial_note(output) if governed else "")
                    )

                # Build response text
                response_parts = []

                if output:
                    response_parts.append(f"Output:\n{output}")

                if result_value is not None:
                    result_str = json.dumps(result_value, indent=2, default=str)
                    response_parts.append(f"Result:\n{result_str}")

                if not response_parts:
                    response_parts.append("Code executed successfully (no output)")

                # Molecules written out here are worth checking, not worth
                # avoiding. Measured over 10,300 screened candidates across 300
                # benchmark runs, the ones the model wrote by hand satisfied the
                # full constraint set 16.6% of the time against 6.1% for
                # enumerated analogues -- 2.7x, and independently 2.4x, 2.5x and
                # 3.2x in the three arms. Directed design beats a blind one-cut
                # sweep; this is the productive channel, and an earlier version
                # of this note steered away from it.
                #
                # What it lacks is a check. Of 2759 hand-written structures
                # 11.5% did not parse, and the loop that builds them almost
                # always ends `if mol is None: continue`, so the loss leaves no
                # trace and no count. Said here rather than in a docstring
                # because this is where it is happening.
                #
                # Silent when the same block generates its candidates: a run
                # that calls the enumerator and also carries a long list of
                # literals is re-pasting molecules it has already tested,
                # because there is nowhere else to keep them.
                handwritten = (
                    0 if "enumerate_analogs" in code
                    else _handwritten_structures(code)
                )
                if handwritten >= HANDWRITTEN_STRUCTURES:
                    response_parts.append(
                        f"\n[{handwritten} molecules here are written out as "
                        "string literals. That is the more productive way to "
                        "generate candidates -- hand-written structures clear a "
                        "full constraint set about 2.7x as often as enumerated "
                        "analogues -- but about one in nine does not parse, and "
                        "`if mol is None: continue` drops those without saying "
                        "so. aevom.mol_from_smiles(s) raises instead, naming the "
                        "mistake; aevom.describe_molecule(s) lists the groups "
                        "actually present, which is how a structure that is not "
                        "the one you meant gets caught before it is scored.]"
                    )

                # If there are visualization events, mention them
                if visualization_events:
                    viz_count = len(visualization_events)
                    response_parts.append(
                        f"\n[{viz_count} visualization(s) triggered in MolStar viewer]"
                    )

                # Create result with visualization events in metadata
                result = ToolResult.text("\n\n".join(response_parts))
                if visualization_events:
                    result.metadata["visualization_events"] = visualization_events

                return result
            else:
                error_msg = error or "Unknown execution error"
                response_text = f"Execution failed: {error_msg}"
                if output:
                    response_text += f"\n\nPartial output:\n{output}"
                if governed:
                    response_text += sandbox_denial_note(f"{error_msg}\n{output}")
                return ToolResult.error(response_text)

        except httpx.TimeoutException as e:
            logger.exception("Failed to call pyexec service")
            where = "Sandbox" if governed else "The pyexec service"
            return ToolResult.error(
                f"{where} did not respond within {timeout_seconds + 10}s "
                f"({type(e).__name__}). Code that runs too long is stopped at its "
                f"own {timeout_seconds}s limit and reported as such, so this was "
                "most likely a stalled connection rather than slow code. The code "
                "may or may not have run."
            )
        except Exception as e:
            logger.exception("Failed to call pyexec service")
            return ToolResult.error(f"Failed to execute code: {str(e) or type(e).__name__}")
