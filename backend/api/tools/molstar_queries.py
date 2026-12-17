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

"""MolQL structure query against a stored structure.

The query runs where ``pdb_ref`` resolves -- in the artifact store -- and the
viewer is then told what to highlight. It used to run the other way round: the
tool emitted an event, the browser executed the MolQL against whatever single
structure Mol* happened to hold, and the answer came back as a selection.

That was wrong in a way nothing reported. ``loadPdb`` clears the scene, so three
``visualize_pdb`` calls leave one structure loaded; a query naming either of the
other two was answered by the one that was. In a PGK run three queries against
three different receptors returned byte-identical ligand listings, the centre
taken from them belonged to a structure the water step had already excluded as
unusable, and docking into the resulting box scored every compound at 0.00.

Running it here also means the caller gets the residues, not just a count: the
old path returned "N atoms in M residues" and a reference, so naming them cost
a second ``python_execute`` call. Half the iterations of that PGK run were that
round trip.

The training resource server has always resolved the reference this way
(``training/nemo_gym_wrapper/app.py``), so this is also what makes the two
paths agree.

MolQL Reference: https://molql.org/
"""

import logging
import os
import random
from typing import Any, Optional

from .base import BaseTool, ContentType, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

#: How long the headless engine gets to answer. Generous: the cost is parsing
#: the structure, which for a large assembly is seconds.
QUERY_TIMEOUT_S = 60.0


def molstar_service_urls() -> list[str]:
    """All configured headless MolQL engine URLs (comma-separated in multi-node training)."""
    raw = os.environ.get("MOLSTAR_SERVICE_URL", "")
    return [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]


def molstar_service_url() -> str:
    """The first headless MolQL engine URL, or empty when none is configured."""
    urls = molstar_service_urls()
    return urls[0] if urls else ""


def server_side_selection_enabled() -> bool:
    """Whether a query is answered here rather than by the browser.

    Read per call rather than at import so a deployment can turn it off
    without a rebuild, and so a test can exercise either path.
    """
    if os.environ.get("AEVOM_FEAT_SERVER_SIDE_SELECTION", "true").lower() not in (
        "true", "1"
    ):
        return False
    return bool(molstar_service_urls())


class MolstarQueryTool(BaseTool):
    """Execute MolQL structure queries in the Molstar 3D viewer.

    This tool accepts a MolQL S-expression string and automatically:
    1. Creates a persistent selection in the viewer
    2. Focuses the camera on the selection
    3. Returns selection statistics (atom/residue counts) for analysis

    The selection data is stored and can be passed to python_execute for
    geometric and chemical analysis.
    """

    @property
    def name(self) -> str:
        return "structure_query"

    @property
    def summary_template(self) -> str:
        return "Running MolQL query..."

    def format_summary(self, arguments: dict) -> str:
        """Generate summary based on the MolQL query."""
        molql = arguments.get("molql", "")

        # Extract a brief description from the MolQL query
        if "entity-type non-polymer" in molql or "entity-type ligand" in molql:
            return "Selecting ligand molecules..."
        elif "entity-type polymer" in molql:
            return "Selecting protein/polymer chains..."
        elif "atom.chain" in molql:
            return "Selecting chain..."
        elif "atom.resname" in molql or "atom.resno" in molql:
            return "Selecting residues..."
        elif "include-surroundings" in molql:
            return "Selecting surrounding residues..."
        elif "sec-struct" in molql:
            return "Selecting secondary structure..."
        elif "atom.el" in molql:
            return "Selecting atoms..."

        return "Selecting structure..."

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        # Reads pdb_ref and stores the selection it matched. The registry only
        # hands storage to tools that declare they use it, and while this said
        # TEXT_ONLY every server-side query failed for want of it.
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        """Get OpenAI-compatible function schema."""
        return {
            "type": "function",
            "function": {
                "name": "structure_query",
                "description": """Execute a MolQL selection query against a specific PDB structure.

The structure to query is identified explicitly by `pdb_ref`. After
`vina_dock`, pass the docked-complex reference returned by the dock to
analyze the bound ligand or its surroundings; to analyze the apo
receptor, pass the original receptor reference.

The query runs against `pdb_ref` itself, not against whatever the viewer
happens to show, so the answer is about the structure you named.

This tool automatically:
1. Returns the atom and residue counts AND the residues it matched, listed by
   chain and number -- so there is no need to call python_execute just to see
   which residues these are
2. Creates a selection reference for python_execute, for the geometry and
   chemistry the listing does not answer
3. Shows the selection in the viewer, loading the queried structure first if
   it is not the one on screen

Use this tool to:
- Select, highlight, or focus on specific parts of a structure, helpful for explaining the structure to the user
- Find residues near a ligand or specific atoms, helpful for analyzing interactions
- Prepare selections for analysis in python_execute

MOLQL SYNTAX:
MolQL uses S-expression (Lisp-like) syntax: (function-name arg1 arg2 :keyword value)

SELECTION GENERATORS:
- (sel.atom.all) - All atoms
- (sel.atom.atoms TEST) - Singleton atoms matching test
- (sel.atom.res TEST) - Atoms grouped by residue
- (sel.atom.chains TEST) - Atoms grouped by chain
- (sel.atom.rings) - Ring structures

ATOM PROPERTIES:
- atom.el - Element symbol (use _C, _N, _Fe, etc.)
- atom.chain - Chain ID
- atom.resname - Residue name (ALA, HEM, etc.)
- atom.resno - Residue sequence number
- atom.name - Atom name (CA, CB, N, O)
- atom.entity-type - polymer, non-polymer, water
- atom.bfactor - B-factor/temperature factor

OPERATORS:
- (= prop value) - Equals
- (!= prop value) - Not equals
- (< prop value), (> prop value) - Comparison
- (in-range prop min max) - Range check
- (and expr1 expr2), (or expr1 expr2), (not expr) - Logic
- (set.has (set val1 val2) prop) - Set membership; the way to match a list of
  discrete values such as residue numbers

There is NO `in` function and NO [a, b, c] list syntax. `(in atom.resno [1, 2])`
is rejected as an error. Use set.has for discrete values, in-range only for a
continuous range.

SELECTION MODIFIERS:
- (sel.atom.include-surroundings SEL :radius N :as-whole-residues true) - Within distance
- (sel.atom.include-connected SEL :bond-test BOND :layer-count N) - Connected atoms
- (sel.atom.except-by SEL :by EXCLUDE) - Exclude atoms
- (sel.atom.union SEL) - Merge into single set

COMMON EXAMPLES:
- Ligand: (sel.atom.res (= atom.entity-type non-polymer))
- Binding site, residues within 5Å of the ligand: (sel.atom.include-surroundings (sel.atom.res (= atom.entity-type non-polymer)) :radius 5 :as-whole-residues true)
- Chain: (sel.atom.chains (= atom.chain A))
- Residue range: (sel.atom.res (in-range atom.resno 50 100))
- Residues by number, e.g. a hotspot list: (sel.atom.res (and (= atom.chain A) (set.has (set 29 30 31 35 43 128) atom.resno)))
- One residue: (sel.atom.res (and (= atom.chain A) (= atom.resname HEM)))
- Backbone: (sel.atom.atoms (set.has (set CA C N O) atom.name))
- Aromatic / charged residues: (sel.atom.res (set.has (set TYR PHE TRP) atom.resname)), (set ASP GLU LYS ARG) for salt bridges
- Metals: (sel.atom.atoms (set.has (set _Fe _Zn _Mg _Ca _Cu) atom.el))
- High B-factor: (sel.atom.res (> atom.bfactor 60))
- Helices (or sheets): (sel.atom.atom-groups :residue-test (atom.sec-struct.is helix) :group-by atom.key.sec-struct)

SELECTION DATA:
The response lists the residues matched, so reading them back needs no second
call:

   structure_query(pdb_ref="pdb_abc12345", molql="(sel.atom.res (= atom.entity-type non-polymer))")
   -> "Selected in pdb_abc12345: 47 atoms in 1 residue ... Residues: A: LIG501"

The atoms and their coordinates are also stored under the returned
selection_* reference. Pass that to python_execute for what the listing
cannot answer -- a centroid, a distance, a per-atom property:

   python_execute(code="...", selection_ref="selection_abc123")

For neighbor-shell / binding-site selections and how to list the residues in
python (and the correct fallback when no viewer is available), load the
'Structure Selection & Neighbor Analysis' skill.""",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pdb_ref": {
                            "type": "string",
                            "description": (
                                "Reference to the PDB structure to query (e.g., "
                                "'pdb_abc12345'). Use the receptor reference for apo "
                                "analysis, or a docked-complex reference returned by "
                                "vina_dock to analyze a specific bound pose."
                            ),
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "molql": {
                            "type": "string",
                            "description": "MolQL S-expression query string. Must be a valid MolQL expression starting with '('.",
                        },
                        "name": {
                            "type": "string",
                            "description": (
                                "Optional short name for the resulting selection "
                                "(e.g. 'pocket'), shown next to its reference so "
                                "you and the user can refer to it later."
                            ),
                        },
                    },
                    "required": ["pdb_ref", "molql"],
                },
            },
        }

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute the MolQL structure query.

        This tool validates the MolQL syntax and returns a specification
        that downstream wrappers (production graph tools, training resource
        server) will parse and execute against the requested PDB structure.

        The frontend / training wrapper will:
        1. Resolve ``pdb_ref`` to PDB content
        2. Create a persistent selection
        3. Focus the camera on the selection (production)
        4. Return selection statistics
        """
        pdb_ref = arguments.get("pdb_ref", "")
        molql = arguments.get("molql", "")

        if not pdb_ref or not pdb_ref.strip():
            return ToolResult.error(
                "pdb_ref is required. Pass the reference to the PDB structure "
                "you want to query (e.g., 'pdb_abc12345'). After vina_dock, "
                "use the docked-complex reference; for apo analysis use the "
                "original receptor reference."
            )

        pdb_ref = pdb_ref.strip()

        if not molql or not molql.strip():
            return ToolResult.error("MolQL expression is required")

        molql = molql.strip()

        # Basic syntax validation
        if not molql.startswith("("):
            return ToolResult.error(
                "MolQL expression must start with '('. "
                "Example: (sel.atom.res (= atom.entity-type non-polymer))"
            )

        if molql.count("(") != molql.count(")"):
            return ToolResult.error(
                f"Unbalanced parentheses in MolQL expression. "
                f"Found {molql.count('(')} opening and {molql.count(')')} closing parentheses."
            )

        name = (arguments.get("name") or "").strip()[:80]

        logger.info(
            f"MolQL query against {pdb_ref}: {molql[:100]}"
            f"{'...' if len(molql) > 100 else ''}"
        )

        if server_side_selection_enabled():
            return await self._run_here(pdb_ref, molql, name)

        # The browser executes it instead. Kept so a deployment without the
        # headless engine still works; it answers about the loaded structure
        # rather than about pdb_ref, which is the defect this replaced.
        logger.warning(
            "Answering structure_query from the viewer: no MOLSTAR_SERVICE_URL "
            "is configured, so the query runs against whatever is loaded rather "
            "than against %s.", pdb_ref,
        )
        return ToolResult(
            content_type=ContentType.STRUCTURE_QUERY,
            data={
                "pdb_ref": pdb_ref,
                "molql": molql,
                "action": "select",
                **({"name": name} if name else {}),
            },
            metadata={"message": "Selection created in the 3D viewer."},
        )

    async def _run_here(self, pdb_ref: str, molql: str, name: str) -> ToolResult:
        """Execute the query against ``pdb_ref`` and store what it matched."""
        from api.selections.format import (
            format_selection_empty_with_hints,
            format_selection_query_error,
            molql_error_summary,
        )
        from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

        if self._storage is None:
            # A server fault, and worded as one: "not available" read as a
            # transient outage, and the agent retried the same calls verbatim.
            return ToolResult.error(
                "structure_query was not given access to session storage, so it "
                f"cannot read {pdb_ref}. This is a server fault: retrying will "
                "not help. Read the structure with python_execute "
                "(aevom.load_pdb) instead."
            )
        try:
            structure = (await self._storage.retrieve(pdb_ref)).decode("utf-8", "replace")
        except (InvalidReferenceError, ArtifactNotFoundError):
            return ToolResult.invalid_arguments(
                f"No structure '{pdb_ref}' in this session. Pass the reference of "
                "the structure to query -- a receptor from fetch_and_clean_pdb or "
                "prepare_receptor, or a docked complex from vina_dock."
            )
        if not structure.strip():
            return ToolResult.invalid_arguments(f"{pdb_ref} holds no structure data.")

        try:
            result = await self._query_service(structure, molql)
        except _QueryRejected as exc:
            # The expression never ran: a syntax problem the model can fix,
            # which must not read as "this structure has no such atoms".
            return ToolResult.error(
                format_selection_query_error(molql_error_summary(str(exc)))
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Headless MolQL query failed")
            return ToolResult.error(
                f"The structure query could not be run: {exc}"
            )

        atoms = result.get("atoms") or []
        if not atoms:
            return ToolResult.error(
                format_selection_empty_with_hints([])
                + f"\n\nThe query ran against {pdb_ref} and matched nothing there."
            )

        stored = await self._store_selection(atoms, molql=molql, name=name or None)
        return ToolResult.text(
            self._describe(stored, pdb_ref, name or None),
            metadata={
                "selection_ref": stored["reference"],
                "selection_provenance": "agent",
                "selection_atom_count": stored["atom_count"],
                "selection_residue_count": stored["residue_count"],
                "pdb_ref": pdb_ref,
                "molql": molql,
                "visualization_events": await self._events(
                    stored, atoms, pdb_ref, structure, name or None
                ),
            },
        )

    async def _query_service(self, structure: str, molql: str) -> dict[str, Any]:
        """The headless engine's answer, or ``_QueryRejected`` for a bad query.

        Supports comma-separated ``MOLSTAR_SERVICE_URL`` pools (used by multi-node
        SLURM training runs), picking randomly across configured hosts and failing
        over on transient transport or HTTP 503 errors while rejecting HTTP 422
        syntax errors immediately.
        """
        from contextlib import nullcontext
        import time
        from urllib.parse import urlparse

        import httpx
        from opentelemetry.trace import Status, StatusCode

        try:
            from api.telemetry import active_tracer

            tracer = active_tracer()
        except Exception:  # noqa: BLE001
            tracer = None

        urls = list(molstar_service_urls())
        if len(urls) > 1:
            random.shuffle(urls)

        last_exc: Optional[Exception] = None
        for attempt, base in enumerate(urls, start=1):
            parsed = urlparse(base)
            span_cm = (
                tracer.start_as_current_span("tool_service.http")
                if tracer is not None
                else nullcontext()
            )
            t0 = time.perf_counter()
            with span_cm as svc_span:
                if svc_span is not None:
                    svc_span.set_attribute("tool.name", self.name)
                    svc_span.set_attribute("tool.service_base_url", base)
                    svc_span.set_attribute("tool.service_host", parsed.hostname or "")
                    svc_span.set_attribute(
                        "tool.service_port",
                        parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80),
                    )
                    svc_span.set_attribute("tool.endpoint", "/query")
                    svc_span.set_attribute("tool.attempt", attempt)
                    svc_span.set_attribute("tool.http.method", "POST")

                try:
                    async with httpx.AsyncClient(timeout=QUERY_TIMEOUT_S) as client:
                        response = await client.post(
                            f"{base}/query",
                            json={"pdb_data": structure, "molql": molql},
                        )
                except httpx.TransportError as exc:
                    last_exc = exc
                    if svc_span is not None:
                        svc_span.set_attribute("tool.http.error_type", type(exc).__name__)
                        svc_span.set_attribute(
                            "tool.http.client_latency_s", round(time.perf_counter() - t0, 4)
                        )
                        svc_span.set_status(Status(StatusCode.ERROR, str(exc)[:200]))
                    if attempt < len(urls):
                        logger.warning(
                            "Headless MolQL host %s failed (%s), trying next host (%d/%d)",
                            base, exc, attempt, len(urls),
                        )
                        continue
                    raise

                latency_s = round(time.perf_counter() - t0, 4)
                if svc_span is not None:
                    svc_span.set_attribute("tool.http.status_code", response.status_code)
                    svc_span.set_attribute("tool.http.client_latency_s", latency_s)

                if response.status_code == 422:
                    # The service answers 422 with the engine's reason in the body
                    # for an expression it cannot parse or compile.
                    try:
                        detail = response.json().get("error", "")
                    except ValueError:
                        detail = ""
                    if svc_span is not None:
                        svc_span.set_status(Status(StatusCode.ERROR, detail[:200] or "422"))
                    raise _QueryRejected(detail or "the expression could not be compiled")

                if response.status_code == 503 and attempt < len(urls):
                    if svc_span is not None:
                        svc_span.set_status(Status(StatusCode.ERROR, "HTTP 503"))
                    logger.warning(
                        "Headless MolQL host %s returned 503, trying next host (%d/%d)",
                        base, attempt, len(urls),
                    )
                    continue

                try:
                    response.raise_for_status()
                except Exception as exc:
                    last_exc = exc
                    if svc_span is not None:
                        svc_span.set_status(Status(StatusCode.ERROR, str(exc)[:200]))
                    raise

                if svc_span is not None:
                    svc_span.set_status(Status(StatusCode.OK))
                return response.json()

        raise last_exc or RuntimeError("No MOLSTAR_SERVICE_URL configured")

    async def _store_selection(
        self, atoms: list[dict[str, Any]], *, molql: str, name: Optional[str]
    ) -> dict[str, Any]:
        from api.selections.service import store_built_selection

        from .selection_tools import _get_redis

        return await store_built_selection(
            atoms,
            storage=self._storage,
            # Tolerant of absence, as the other selection tools are: the
            # artifact is the selection, and Redis only makes it visible in
            # the next turn's [SELECTION STATE].
            redis_client=_get_redis(),
            session_id=self._session_id or "",
            provenance="agent",
            scope="residue",
            name=name,
            molql=molql,
            commit=getattr(self._storage, "commit", None),
        )

    @staticmethod
    def _describe(stored: dict[str, Any], pdb_ref: str, name: Optional[str]) -> str:
        """The counts, the residues, and the reference.

        The residue listing is the point: a caller that can read the residues
        here does not spend a second tool call to name them.
        """
        from api.selections.format import format_selection_success

        label = f" '{name}'" if name else ""
        listing = stored.get("residue_listing") or ""
        lines = [
            f"Selected{label} in {pdb_ref}: "
            + format_selection_success(
                stored["atom_count"], stored["residue_count"], stored["reference"]
            )
        ]
        if listing:
            lines.append(f"Residues: {listing}")
        return "\n".join(lines)

    async def _events(
        self,
        stored: dict[str, Any],
        atoms: list[dict[str, Any]],
        pdb_ref: str,
        structure: str,
        name: Optional[str],
    ) -> list[dict[str, Any]]:
        """Show the result: load the queried structure if it is not shown, then
        highlight. Highlighting without the load would light up residue numbers
        of whatever else was on screen, which is the old defect in miniature.
        """
        from .selection_tools import show_event

        events: list[dict[str, Any]] = []
        if not await self._is_loaded(pdb_ref):
            events.append({
                "type": "visualize_pdb",
                "pdb": structure,
                "label": pdb_ref,
                "format": self._structure_format(pdb_ref),
                "pdb_ref": pdb_ref,
            })
        events.append(
            show_event(stored["reference"], atoms, name=name, pdb_ref=pdb_ref)
        )
        return events

    def _structure_format(self, pdb_ref: str) -> str:
        from .visualization import MMCIF_TYPES

        try:
            data_type = (self._storage.get_data_type(pdb_ref) or "pdb").lower()
        except Exception:  # noqa: BLE001
            return "pdb"
        return "mmcif" if data_type in MMCIF_TYPES else "pdb"

    async def _is_loaded(self, pdb_ref: str) -> bool:
        """Whether the viewer is already showing ``pdb_ref``.

        Best-effort: the viewer state is only as good as what the frontend
        last reported, so a false negative costs a redundant load and a camera
        reset, never a wrong answer.
        """
        from .viewer_state import get_current_viewer_state

        try:
            state = await get_current_viewer_state(self._request_id or "default")
        except Exception:  # noqa: BLE001
            return False
        return any(s.pdb_ref == pdb_ref for s in state.structures)


class _QueryRejected(Exception):
    """The MolQL expression could not be compiled; the message says why."""
