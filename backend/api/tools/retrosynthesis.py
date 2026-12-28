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

"""Retrosynthetic route search via the retrosynth container service.

The gap this closes: Aevom can enumerate analogues (``genmol``, fragment
linking, scaffold hopping), dock them, and score their properties, and the only
synthesizability signal in that whole loop was the SA score inside
``molecule_gates``. SA score is a complexity heuristic computed from how common
a molecule's atom environments are in known compounds. It never looks for a
route and never consults a catalog, so it cannot distinguish a tedious but
routine five-step synthesis from something nobody can make, and it rates both
the same way. A programme that optimizes against it alone produces compounds
that score well and cannot be ordered.

This tool asks the other question: is there a path to purchasable material, how
long is it, and what would you buy. The two signals are wrong in different
places, which is why both are kept.

Design notes:

The service is optional. The policy network and stock files are about a
gigabyte and are licensed by their publishers, not vendored here, so a
deployment that has not installed them should behave as though the tool does
not exist rather than offering it and failing. ``retrosynth_enabled()`` gates
registration on an explicit ``RETROSYNTH_SERVICE_URL``, the same shape as the
NIM tools dropping out without an NVIDIA key.

"No route found" is never reported as "cannot be made". A search that hit its
time budget is reported as exactly that, with the budget named, because the
action it calls for -- search longer -- is different from the action an
exhaustive failure calls for, and the model cannot tell them apart from a bare
verdict. This matters more than it sounds: the agent is being asked to discard
candidates on this signal.
"""

import csv
import io
import logging
import os
from typing import Any

from api.storage import (
    ArtifactNotFoundError,
    DataStorageError,
    InvalidReferenceError,
    format_storage_message,
    sdf_record_smiles,
)

from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

# Environment variable that both points at the service and opts the deployment
# in. Unset means the models were never installed, and the tool stays out of
# the catalog entirely.
SERVICE_URL_VAR = "RETROSYNTH_SERVICE_URL"

# Matches the service's own per-request ceiling, checked here so an over-large
# batch fails with actionable advice instead of an HTTP error. Far below the
# 256 the property oracles take: this is tens of seconds of tree search per
# molecule, not a batched forward pass.
MAX_MOLECULES = 8

# Column width for the SMILES column of the rendered table.
SMILES_COLUMN_WIDTH = 34


def retrosynth_enabled() -> bool:
    """Whether this deployment installed the retrosynthesis models.

    Gating on the URL rather than probing the service keeps registration
    synchronous and makes the decision explicit: an operator who mounted the
    models sets the variable, and nobody else pays for a tool that cannot run.
    """
    return bool(os.environ.get(SERVICE_URL_VAR, "").strip())


class PlanSynthesisTool(ContainerTool):
    """Search for synthetic routes to one or more molecules.

    Data Flow:
        Input: inline SMILES strings and/or SMILES references
        Output: a per-molecule route verdict, plus a stored CSV
    """

    @property
    def name(self) -> str:
        return "plan_synthesis"

    @property
    def summary_template(self) -> str:
        return "Searching for synthetic routes..."

    @property
    def service_url(self) -> str:
        """URL of the retrosynthesis service container."""
        return os.environ.get(SERVICE_URL_VAR, "http://retrosynth:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        """Takes references, and stores the results table."""
        return DataIOCategory.BOTH

    @property
    def batch_argument(self) -> str:
        # One call plans the whole list for one budget unit.
        return "smiles"

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        """Get OpenAI-compatible function schema."""
        return {
            "type": "function",
            "function": {
                "name": "plan_synthesis",
                "description": (
                    "Search for a retrosynthetic route to each molecule, using "
                    "AiZynthFinder's neural-network-guided tree search over "
                    "purchasable building blocks.\n\n"
                    "Answers a different question from the SA score in "
                    "molecule_gates. SA score asks whether a molecule looks "
                    "complicated; this asks whether there is an actual path to "
                    "material you can buy, how many steps it is, and what the "
                    "starting materials are. Use it before committing to a "
                    "candidate series, and on the shortlist you intend to "
                    "report -- not on every enumerated analogue, because each "
                    "molecule costs tens of seconds of search.\n\n"
                    f"Plans at most {MAX_MOLECULES} molecules per call. Filter "
                    "with molecule_gates first and plan the survivors.\n\n"
                    "Read the verdict carefully. 'No route found' means the "
                    "search did not find one within its time budget, which is "
                    "NOT the same as the molecule being unmakeable -- the "
                    "response says when the budget was the limit. Report it "
                    "that way: a route search is evidence about the search, "
                    "and only indirectly about the chemistry."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "smiles": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "SMILES strings to plan routes for, passed "
                                "inline."
                            ),
                        },
                        "smiles_refs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "References to stored SMILES artifacts (e.g. "
                                "['smiles_abc123']). An artifact containing "
                                "several lines is read as several molecules. "
                                "An SDF reference plans every record; "
                                "'sdf_abc123:4' plans just record 4."
                            ),
                            "x-aevom-reference": {"data_type": "smiles"},
                        },
                        "time_limit_s": {
                            "type": "number",
                            "description": (
                                "Per-molecule search budget in seconds. Raise "
                                "it when a molecule came back unsolved with "
                                "the search reported as exhausted; the service "
                                "clamps it to its own maximum."
                            ),
                        },
                        "description": {
                            "type": "string",
                            "description": (
                                "Optional label for the stored results CSV."
                            ),
                        },
                    },
                },
            },
        }

    async def _collect_smiles(
        self, inline: list[str], refs: list[str]
    ) -> tuple[list[str], dict[str, str], list[str], ToolResult | None]:
        """Gather the molecules to plan from both input forms.

        Mirrors ``admet_predict``: duplicates are dropped (they plan
        identically and waste a row), SDF references are read record by record,
        and an unreadable reference is an error rather than a silent omission.
        """
        smiles: list[str] = []
        origin: dict[str, str] = {}
        skipped: list[str] = []

        def add(entry: str, source: str = "") -> None:
            entry = entry.strip()
            if not entry or entry in origin or entry in smiles:
                return
            smiles.append(entry)
            if source:
                origin[entry] = source

        for entry in inline:
            if isinstance(entry, str):
                add(entry)

        for ref in refs:
            if not isinstance(ref, str) or not ref.strip():
                continue
            ref = ref.strip()
            if ref.startswith("sdf_"):
                try:
                    found, unread = await sdf_record_smiles(self._storage, ref)
                except (DataStorageError, ValueError) as exc:
                    return [], {}, [], ToolResult.error(
                        f"Could not read the molecules in '{ref}': {exc}"
                    )
                for entry, source in found:
                    add(entry, source)
                skipped.extend(unread)
                continue
            try:
                content = await self._storage.retrieve(ref)
            except InvalidReferenceError:
                return [], {}, [], ToolResult.error(
                    f"Invalid SMILES reference: '{ref}'. A reference looks "
                    f"like 'smiles_abc12345' and comes from a previous tool "
                    f"call or from aevom.store_smiles() in python_execute."
                )
            except ArtifactNotFoundError:
                return [], {}, [], ToolResult.error(
                    f"No SMILES found for reference '{ref}'. Store the "
                    f"molecule first, then pass the reference it returns."
                )

            text = content.decode("utf-8", errors="replace")
            for line in text.splitlines():
                add(line.split()[0] if line.split() else "", ref)

        return smiles, origin, skipped, None

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Plan routes for the requested molecules."""
        inline = arguments.get("smiles") or []
        refs = arguments.get("smiles_refs") or []
        time_limit = arguments.get("time_limit_s")
        description = arguments.get("description")

        if isinstance(inline, str):
            inline = [inline]
        if isinstance(refs, str):
            refs = [refs]

        if not inline and not refs:
            return ToolResult.error(
                "Nothing to plan. Pass SMILES strings in `smiles`, or "
                "references to stored SMILES in `smiles_refs`."
            )

        if refs and self._storage is None:
            return ToolResult.error(
                "Storage service not available, so smiles_refs cannot be "
                "resolved. Pass the SMILES strings inline instead."
            )

        smiles, origin, skipped, failure = await self._collect_smiles(inline, refs)
        if failure is not None:
            return failure

        if not smiles:
            return ToolResult.error(
                "No usable SMILES were found in the inputs. Check that the "
                "references point at non-empty SMILES artifacts."
            )

        if len(smiles) > MAX_MOLECULES:
            return ToolResult.error(
                f"{len(smiles)} molecules exceeds the {MAX_MOLECULES} per call "
                f"limit -- a route search is tens of seconds each. Filter with "
                f"molecule_gates first and plan only the survivors, or split "
                f"the set across calls."
            )

        payload: dict[str, Any] = {"smiles": smiles}
        if isinstance(time_limit, (int, float)) and not isinstance(time_limit, bool):
            payload["time_limit_s"] = float(time_limit)

        try:
            # Generous: the per-molecule budget is the service's to enforce,
            # and the whole batch runs serially behind one search worker.
            response = await self._call_service(
                endpoint="/plan",
                method="POST",
                json_data=payload,
                timeout=900.0,
            )
        except Exception as exc:
            logger.exception("Route search failed")
            return ToolResult.error(
                f"Failed to call the retrosynthesis service: {exc}. The "
                f"service needs its model files mounted; see "
                f"docs/retrosynthesis.md."
            )

        if not response.get("success"):
            return ToolResult.error(
                f"Route search failed: "
                f"{response.get('error', 'Unknown error from the service')}"
            )

        results = response.get("results") or []
        if not results:
            return ToolResult.error(
                "The retrosynthesis service planned none of the molecules."
            )

        return await self._render(
            results=results,
            failed=response.get("failed") or [],
            skipped=skipped,
            origin=origin,
            description=description,
        )

    async def _render(
        self,
        results: list[dict[str, Any]],
        failed: list[dict[str, Any]],
        skipped: list[str],
        origin: dict[str, str],
        description: str | None,
    ) -> ToolResult:
        """Turn the service response into a table, a CSV artifact and a message."""
        csv_ref = await self._store_csv(results, description)

        lines: list[str] = []
        if len(results) == 1:
            lines.extend(self._render_single(results[0]))
        else:
            lines.extend(self._render_table(results))

        solved = [row for row in results if row.get("solved")]
        unsolved = [row for row in results if not row.get("solved")]
        lines.append("")
        lines.append(
            f"{len(solved)} of {len(results)} molecule(s) have a route to "
            f"purchasable starting materials."
        )

        # The honest caveat, stated where the verdict is rather than in the
        # schema where it is read once. An agent discarding candidates on this
        # signal needs to know what the signal is.
        exhausted = [row for row in unsolved if row.get("search_exhausted")]
        if exhausted:
            names = ", ".join(self._truncate(row["smiles"]) for row in exhausted[:3])
            more = f" (and {len(exhausted) - 3} more)" if len(exhausted) > 3 else ""
            lines.append(
                f"The search hit its time budget on {names}{more} without "
                f"finding a route. That is a limit of the search, not a verdict "
                f"on the molecule -- raise time_limit_s to look harder before "
                f"concluding anything, and do not report these as unmakeable."
            )
        elif unsolved:
            lines.append(
                "The searches that found no route completed within their "
                "budget, which is stronger evidence -- but it still means the "
                "policy found no disconnection to in-stock material, not that "
                "no chemist could make it."
            )

        if failed:
            shown = ", ".join(
                f"{self._truncate(str(row.get('smiles', '')))} ({row.get('error', 'unknown')})"
                for row in failed[:3]
            )
            lines.append("")
            lines.append(f"{len(failed)} molecule(s) could not be searched: {shown}")

        if skipped:
            lines.append("")
            lines.append(
                f"{len(skipped)} SDF record(s) held no readable molecule and "
                f"were not planned."
            )

        if csv_ref:
            lines.append("")
            lines.append(
                format_storage_message(
                    data_type="csv",
                    reference=csv_ref,
                    source_description=(
                        f"Synthesis route search for {len(results)} molecule(s)"
                    ),
                    accepting_tools=["python_execute"],
                )
            )
            lines.append(
                f"Its columns are: smiles, solved, steps, linear_steps, "
                f"n_building_blocks, n_purchasable, search_exhausted, "
                f"building_blocks. aevom.load_table('{csv_ref}') returns one "
                f"dict per row, keyed by exactly those names."
            )

        metadata: dict[str, Any] = {
            "num_molecules": len(results),
            "num_solved": len(solved),
            "routes": {row["smiles"]: row for row in results},
        }
        if csv_ref:
            metadata["csv_ref"] = csv_ref
        if origin:
            metadata["smiles_origin"] = origin
        if failed:
            metadata["failed"] = failed

        return ToolResult.text("\n".join(lines), metadata=metadata)

    async def _store_csv(
        self, results: list[dict[str, Any]], description: str | None
    ) -> str | None:
        """Store the full results as CSV, returning its reference."""
        if self._storage is None:
            return None

        buffer = io.StringIO()
        # lineterminator="\n" for the same reason admet_predict does it: the
        # sandbox has no csv module and splits on "\n" by hand, so a CRLF
        # welds a stray "\r" onto the last field of every row.
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "smiles",
                "solved",
                "steps",
                "linear_steps",
                "n_building_blocks",
                "n_purchasable",
                "search_exhausted",
                "building_blocks",
            ]
        )
        for row in results:
            route = row.get("top_route") or {}
            blocks = route.get("building_blocks") or []
            # Step counts only mean anything on a solved route. An unsolved
            # search still reports the best partial tree, and for a molecule
            # with no disconnection at all that tree is the target alone --
            # zero reactions. Writing that 0 makes "rank by steps ascending",
            # the obvious thing to do with this file in python_execute, put
            # the unmakeable molecules at the top. Seen on cubane against the
            # live service.
            solved = bool(row.get("solved"))
            writer.writerow(
                [
                    row.get("smiles", ""),
                    row.get("solved", False),
                    self._blank_if_none(row.get("steps")) if solved else "",
                    self._blank_if_none(row.get("depth")) if solved else "",
                    route.get("n_building_blocks", ""),
                    route.get("n_purchasable", ""),
                    row.get("search_exhausted", False),
                    # One cell, pipe-separated: the sandbox reader splits rows
                    # on commas, so a comma-joined list would silently become
                    # several columns.
                    "|".join(block.get("smiles", "") for block in blocks),
                ]
            )

        try:
            return await self._storage.store(
                data_type="csv",
                content=buffer.getvalue().encode("utf-8"),
                metadata={
                    "source": "plan_synthesis",
                    "num_molecules": len(results),
                },
                description=description or "Synthesis route search",
            )
        except Exception:
            logger.exception("Failed to store the route search CSV")
            return None

    @staticmethod
    def _blank_if_none(value: Any) -> Any:
        """Render an absent step count as empty rather than the string 'None'."""
        return "" if value is None else value

    @staticmethod
    def _truncate(smiles: str) -> str:
        """Shorten a SMILES for a fixed-width column."""
        if len(smiles) > SMILES_COLUMN_WIDTH:
            return smiles[: SMILES_COLUMN_WIDTH - 1] + "~"
        return smiles

    @classmethod
    def _render_single(cls, row: dict[str, Any]) -> list[str]:
        """Render one molecule as a labelled list, as molecule_info does."""
        lines = [f"Synthesis route search for {row.get('smiles', '')}:"]
        if row.get("solved"):
            route = row.get("top_route") or {}
            lines.append(
                f"- Route found: {route.get('steps')} step(s), "
                f"{route.get('depth')} linear"
            )
            lines.append(
                f"- Starting materials ({route.get('n_building_blocks', 0)}), "
                f"all purchasable:"
            )
            for block in (route.get("building_blocks") or [])[:8]:
                lines.append(f"    {block.get('smiles', '')}")
        else:
            lines.append("- No route to purchasable starting materials was found")
            route = row.get("top_route") or {}
            missing = route.get("missing_building_blocks") or []
            if missing:
                lines.append(
                    f"- The best partial route still needs: "
                    f"{', '.join(entry for entry in missing[:5])}"
                )
        if row.get("search_seconds") is not None:
            lines.append(f"- Searched for {row['search_seconds']}s")
        lines.append(f"- Routes examined: {row.get('n_routes', 0)}")
        return lines

    @classmethod
    def _render_table(cls, results: list[dict[str, Any]]) -> list[str]:
        """Render many molecules as a fixed-width table."""
        headers = ["route", "steps", "linear", "blocks", "buyable"]
        rows: list[list[str]] = []
        for row in results:
            route = row.get("top_route") or {}
            verdict = "yes" if row.get("solved") else "no"
            if not row.get("solved") and row.get("search_exhausted"):
                verdict = "timeout"
            rows.append(
                [
                    cls._truncate(row.get("smiles", "")),
                    verdict,
                    str(cls._blank_if_none(row.get("steps")) or "-"),
                    str(cls._blank_if_none(row.get("depth")) or "-"),
                    str(route.get("n_building_blocks", "-")),
                    str(route.get("n_purchasable", "-")),
                ]
            )

        widths = [len(header) for header in ["molecule", *headers]]
        for row_cells in rows:
            for index, cell in enumerate(row_cells):
                widths[index] = max(widths[index], len(cell))

        def line(cells: list[str]) -> str:
            return "  ".join(
                cell.ljust(widths[index]) if index == 0 else cell.rjust(widths[index])
                for index, cell in enumerate(cells)
            )

        out = [
            f"Synthesis route search for {len(results)} molecules:",
            "",
            line(["molecule", *headers]),
            "  ".join("-" * width for width in widths),
        ]
        out.extend(line(row_cells) for row_cells in rows)
        out.append("")
        out.append(
            "route=yes means every starting material of the best route is in "
            "a configured catalog. timeout means the search ran out of time, "
            "not that the molecule is unmakeable. steps is the total number of "
            "reactions; linear is the longest chain, which is what sets how "
            "long the synthesis takes."
        )
        return out
