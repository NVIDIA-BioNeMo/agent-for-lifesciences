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

"""ADMET property prediction via the admet container service.

The question this tool answers is the one a medicinal chemist asks immediately
after "does it bind?": will it also kill the patient, reach the target tissue,
dissolve, and survive first pass. Aevom could not answer any of that before this
tool existed -- affinity was the only axis it could measure, and optimizing a
single axis is how a programme produces a potent compound nobody can dose.

Design notes worth knowing before editing:

Predictions come back as a table, not prose. A lead-optimization loop scores tens
of analogues at a time, and the useful shape of that answer is a grid the model
can scan down a column of. The full grid is also stored as CSV, because ranking
thirty candidates on a weighted sum of eight properties is python_execute's job,
not the model's.

The property catalog lives in the service, not here. This module knows the eight
core-panel names only so its schema documentation can list them; every actual
name resolution (aliases, unknown names) happens service-side, and the service
reports what it did not recognize. That keeps one copy of the domain knowledge.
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

from . import budget
from .base import ContainerTool, DataIOCategory, ToolResult

logger = logging.getLogger(__name__)

# Documentation only -- the service owns resolution. Kept here so the schema can
# tell the model what it can ask for without a round trip.
CORE_PANEL_DOC = (
    "hERG (cardiac liability), BBB (blood-brain barrier), solubility, "
    "CYP3A4 (drug-drug interaction), clearance (hepatocyte), Caco-2 "
    "(permeability), PPBR (plasma protein binding), AMES (mutagenicity)"
)

# Beyond this many molecules the rendered table stops being something the model
# reads and starts being something it should be ranking in python_execute. The
# CSV artifact holds every row regardless.
MAX_RENDERED_ROWS = 20

# Column width for the SMILES column of the rendered table. Enough to tell
# analogues apart; the CSV has them in full.
SMILES_COLUMN_WIDTH = 34

# Significant figures in a rendered prediction. Six, because the agent subtracts
# these values from a baseline and compares the difference to a threshold, and
# three significant figures turned a 0.0998 improvement into a passing 0.100.
VALUE_PRECISION = 6

# Matches the service's own per-request ceiling, checked here so an over-large
# batch fails with actionable advice instead of an HTTP error.
MAX_MOLECULES = 256

# Below this, the response says the batch was small. Twenty is generous: a
# screen of twenty analogues contains a satisfying molecule about three quarters
# of the time at the hit rates analogue screening actually runs at, and the
# whole point of a batched oracle is that a bigger set is free.
SMALL_BATCH = 20

# How many distinct molecules a screen should have measured before it is fair to
# call the chemistry hard. A hundred is the low end of what works: the fraction
# of analogues satisfying a full constraint set runs at a few percent, and across
# twenty-three failed lead-optimisation runs the median screen was well under
# this while a median of eleven of fifteen oracle calls went unspent. A batch of
# thirty is not a small batch by the rule above, and thirty is still too few --
# which is why this counts the session rather than the call.
SMALL_SCREEN = 100


class AdmetPredictTool(ContainerTool):
    """Predict ADMET properties for one or more molecules.

    Data Flow:
        Input: inline SMILES strings and/or SMILES references
        Output: a rendered table, plus a stored CSV of the full results
    """

    @property
    def name(self) -> str:
        return "admet_predict"

    @property
    def summary_template(self) -> str:
        return "Predicting ADMET properties..."

    @property
    def service_url(self) -> str:
        """URL of the ADMET service container."""
        return os.environ.get("ADMET_SERVICE_URL", "http://admet:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        """Takes references, and stores the results table."""
        return DataIOCategory.BOTH

    SMALL_BATCH = SMALL_BATCH

    @property
    def batch_argument(self) -> str:
        # One call scores the whole list for one budget unit.
        return "smiles"

    @property
    def is_async(self) -> bool:
        return False

    def get_schema(self) -> dict[str, Any]:
        """Get OpenAI-compatible function schema."""
        return {
            "type": "function",
            "function": {
                "name": "admet_predict",
                "description": (
                    "Predict ADMET properties (absorption, distribution, "
                    "metabolism, excretion, toxicity) for one or more molecules "
                    "using the ADMET-AI ensemble.\n\n"
                    f"The default panel is eight properties: {CORE_PANEL_DOC}. "
                    "Pass `properties` to request others (CYP2D6, DILI, LD50, "
                    "half-life, VDss, QED, ...), or ['all'] for everything.\n\n"
                    "Score every candidate you are considering in ONE call -- "
                    "the ensemble batches efficiently, and comparing analogues "
                    "is the point. The full results are also stored as a CSV, "
                    "so use python_execute with aevom.load() to rank or "
                    "filter a large set rather than eyeballing the table.\n\n"
                    "These are model predictions, not measurements. Treat them "
                    "as a filter that removes clear liabilities, and say so when "
                    "reporting them. Direction is not always obvious: high "
                    "blood-brain barrier penetration is required for a CNS "
                    "target and a liability for a peripheral one, so state what "
                    "you are optimizing for before calling a value good."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "smiles": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "SMILES strings to score, passed inline. Use "
                                "this for candidates you have just enumerated."
                            ),
                        },
                        "smiles_refs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "References to stored SMILES artifacts (e.g. "
                                "['smiles_abc123']). An artifact containing "
                                "several lines is read as several molecules, so "
                                "a stored candidate list works here. An SDF "
                                "reference scores every record in the file; "
                                "'sdf_abc123:4' scores just record 4."
                            ),
                            "x-aevom-reference": {"data_type": "smiles"},
                        },
                        "properties": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Property names or aliases to return. Omit for "
                                "the eight-property core panel; pass ['all'] "
                                "for every property the ensemble predicts."
                            ),
                        },
                        "baselines": {
                            "type": "object",
                            "description": (
                                "Property name to its baseline value, from the "
                                "molecule you are optimizing away from. Given "
                                "these, the response also prints the change "
                                "from baseline per property -- which is what an "
                                "optimization brief sets its thresholds on, and "
                                "is error-prone to do by hand against a rounded "
                                "table. Keys may be written the way a brief "
                                "writes them ('herg', 'bbb')."
                            ),
                            "additionalProperties": {"type": "number"},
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
        """Gather the molecules to score from both input forms.

        Returns:
            ``(smiles, origin, skipped, error_result)`` where ``origin`` maps
            each SMILES to the reference it came from, for the results table,
            and ``skipped`` describes SDF records that had no readable
            molecule. When ``error_result`` is not None the caller returns it
            unchanged.
        """
        smiles: list[str] = []
        origin: dict[str, str] = {}
        skipped: list[str] = []

        def add(entry: str, source: str = "") -> None:
            entry = entry.strip()
            # Duplicates score identically and waste a column of the table.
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
                # An SDF is read through its record index, so a library of
                # molecules scores as a library, each row traced to its record.
                try:
                    found, unread = await sdf_record_smiles(self._storage, ref)
                except (DataStorageError, ValueError) as exc:
                    return [], {}, [], ToolResult.error(f"Could not read the molecules in '{ref}': {exc}")
                for entry, source in found:
                    add(entry, source)
                skipped.extend(unread)
                continue
            try:
                content = await self._storage.retrieve(ref)
            except InvalidReferenceError:
                return (
                    [],
                    {},
                    [],
                    ToolResult.error(
                        f"Invalid SMILES reference: '{ref}'. A reference looks "
                        f"like 'smiles_abc12345' and comes from a previous tool "
                        f"call or from aevom.store_smiles() in python_execute."
                    ),
                )
            except ArtifactNotFoundError:
                return (
                    [],
                    {},
                    [],
                    ToolResult.error(
                        f"No SMILES found for reference '{ref}'. Store the "
                        f"molecule first, then pass the reference it returns."
                    ),
                )

            text = content.decode("utf-8", errors="replace")
            for line in text.splitlines():
                # Tolerate the .smi convention of "SMILES<whitespace>name".
                add(line.split()[0] if line.split() else "", ref)

        return smiles, origin, skipped, None

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Predict ADMET properties for the requested molecules.

        Args:
            arguments: Dict with 'smiles' and/or 'smiles_refs', plus optional
                'properties' and 'description'.

        Returns:
            ToolResult with the rendered table and a CSV reference, or an error.
        """
        inline = arguments.get("smiles") or []
        refs = arguments.get("smiles_refs") or []
        requested = arguments.get("properties") or None
        description = arguments.get("description")
        baselines = arguments.get("baselines") or None
        if baselines is not None and not isinstance(baselines, dict):
            return ToolResult.error(
                "`baselines` must be an object mapping a property name to its "
                "baseline value, e.g. {\"herg\": 0.4655, \"bbb\": 0.9551}."
            )

        if isinstance(inline, str):
            inline = [inline]
        if isinstance(refs, str):
            refs = [refs]

        if not inline and not refs:
            return ToolResult.error(
                "Nothing to score. Pass SMILES strings in `smiles`, or "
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
                + (f" {self._describe_invalid(skipped)}" if skipped else "")
            )

        if len(smiles) > MAX_MOLECULES:
            return ToolResult.error(
                f"{len(smiles)} molecules exceeds the {MAX_MOLECULES} per call "
                f"limit. Split them across calls, or filter with molecule_info "
                f"first and only score the survivors."
            )

        payload: dict[str, Any] = {"smiles": smiles}
        if requested:
            payload["properties"] = list(requested)

        try:
            # A full batch is seconds of compute, but the first request after a
            # cold start also waits out the ensemble load, which is tens of
            # seconds. The timeout covers the second case.
            response = await self._call_service(
                endpoint="/predict",
                method="POST",
                json_data=payload,
                timeout=300.0,
            )
        except Exception as e:
            logger.exception("ADMET prediction failed")
            return ToolResult.error(
                f"Failed to call the ADMET service: {e}. The service loads a "
                f"large model ensemble at startup and may still be warming up."
            )

        if not response.get("success"):
            error = response.get("error", "Unknown error from the ADMET service")
            unknown = response.get("unknown_properties") or []
            message = f"ADMET prediction failed: {error}"
            if unknown:
                message += f"\nUnrecognized property names: {', '.join(unknown)}"
            return ToolResult.error(message)

        invalid = [*skipped, *(response.get("invalid_smiles") or [])]
        results = response.get("results") or []
        if not results:
            return ToolResult.error(
                "The ADMET service scored none of the molecules. "
                + self._describe_invalid(invalid)
            )

        return await self._render(
            results=results,
            property_info=response.get("property_info") or [],
            invalid=invalid,
            unknown=response.get("unknown_properties") or [],
            origin=origin,
            description=description,
            baselines=baselines,
        )

    async def _screen_note(self, scored_now: int) -> str:
        """Say how big the screen is, not just how big this call was.

        The old rule fired below twenty molecules in one call, which let the
        real failure through: batches of twenty to forty against several hundred
        enumerated analogues, repeated four or five times, and then a conclusion
        that the task was infeasible with two thirds of the oracle budget
        unspent. The number that matters is cumulative, so it is counted from
        the session's ledger rather than from this request.
        """
        if scored_now <= 0:
            return ""

        screened = scored_now
        try:
            from .candidates import load_candidates

            rows = await load_candidates()
            distinct = {row.get("smiles") for row in rows if row.get("smiles")}
            screened = max(screened, len(distinct))
        except Exception:  # noqa: BLE001 - the ledger is an optimisation
            logger.debug("Could not size the screen from the ledger", exc_info=True)

        calls_left: int | None = None
        try:
            verdict = await budget.current_state(self._session_id, self.name)
            if verdict is not None and verdict.state is not None:
                calls_left = verdict.state.remaining
        except Exception:  # noqa: BLE001
            logger.debug("Could not read the admet budget", exc_info=True)

        if scored_now >= self.SMALL_BATCH and screened >= SMALL_SCREEN:
            return ""

        parts = [f"Scored {scored_now} molecule(s) here"]
        if screened > scored_now:
            parts.append(f"{screened} distinct molecules this session")
        note = ", ".join(parts) + "."

        if screened < SMALL_SCREEN:
            note += (
                f" A screen that has measured fewer than {SMALL_SCREEN} molecules "
                f"is usually too small to contain an answer -- the fraction of "
                f"analogues satisfying a full constraint set runs at a few "
                f"percent."
            )
        note += (
            f" One call takes up to {MAX_MOLECULES} molecules for the same cost "
            f"and the same wait, so pass the whole surviving set at once rather "
            f"than a few at a time."
        )
        if calls_left:
            note += f" You have {calls_left} call(s) of this oracle left."
        return note

    @staticmethod
    def _describe_invalid(invalid: list[str]) -> str:
        """Name the inputs RDKit could not parse."""
        if not invalid:
            return ""
        shown = ", ".join(entry[:60] for entry in invalid[:5])
        suffix = f" (and {len(invalid) - 5} more)" if len(invalid) > 5 else ""
        return f"{len(invalid)} SMILES could not be parsed: {shown}{suffix}"

    async def _render(
        self,
        results: list[dict[str, Any]],
        property_info: list[dict[str, Any]],
        invalid: list[str],
        unknown: list[str],
        origin: dict[str, str],
        description: str | None,
        baselines: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Turn the service response into a table, a CSV artifact and a message."""
        # Column order follows the service's property_info, which follows the
        # order the properties were requested in.
        columns = [info["name"] for info in property_info]
        by_name = {info["name"]: info for info in property_info}

        csv_ref = await self._store_csv(results, columns, description)

        lines: list[str] = []
        if len(results) == 1:
            lines.extend(self._render_single(results[0], columns, by_name))
        else:
            lines.extend(self._render_table(results, columns, by_name))
            lines.append("")
            lines.append("Legend:")
            for name in columns:
                info = by_name.get(name, {})
                units = f" [{info['units']}]" if info.get("units") else ""
                direction = info.get("direction", "")
                hint = {
                    "lower": "lower is better",
                    "higher": "higher is better",
                    "context": "depends on the programme",
                }.get(direction, "")
                hint = f" -- {hint}" if hint else ""
                lines.append(
                    f"  {info.get('abbrev', name)} = {info.get('label', name)}"
                    f"{units}{hint}"
                )

        unmatched_baselines: list[str] = []
        if baselines:
            matched, unmatched_baselines = self._match_baselines(baselines, columns)
            if matched:
                if len(results) == 1:
                    lines.extend(
                        self._render_single_deltas(results[0], matched, by_name)
                    )
                else:
                    lines.extend(self._render_deltas(results, matched, by_name))

        # A call that scores a handful when it could have scored hundreds is the
        # quiet way a screen stays too small. Prose does not fix it -- told in
        # its system prompt that twenty candidates is a coin flip, the agent
        # enumerated several hundred, filtered to two hundred, and then fed
        # them to this tool five at a time, 567 calls at a median batch of 5.
        # So the point of use says so, on every call, where the number is.
        screen_note = await self._screen_note(len(results))
        if screen_note:
            lines.append("")
            lines.append(screen_note)

        if unmatched_baselines:
            lines.append("")
            lines.append(
                f"No column matched these baselines, so no change was computed "
                f"for them: {', '.join(unmatched_baselines)}. Name them as the "
                f"results do, or request those properties."
            )
        if invalid:
            lines.append("")
            lines.append(self._describe_invalid(invalid))
        if unknown:
            lines.append("")
            lines.append(
                f"Ignored unrecognized property names: {', '.join(unknown)}."
            )

        if csv_ref:
            lines.append("")
            lines.append(
                format_storage_message(
                    data_type="csv",
                    reference=csv_ref,
                    source_description=(
                        f"ADMET predictions for {len(results)} molecule(s)"
                    ),
                    accepting_tools=["python_execute"],
                )
            )
            # The table above is printed with short labels and the file is
            # written with the model's own property names, so a reader that
            # indexes by what it just read gets a KeyError. Naming the columns
            # here costs one line and removes the guess; aevom.load_table parses
            # the file, which the sandbox cannot do by hand because it has
            # neither `csv` nor `pandas`.
            lines.append(
                f"Its columns are: smiles, {', '.join(columns)}. "
                f"aevom.load_table('{csv_ref}') returns one dict per row, keyed "
                "by exactly those names."
            )
            if len(results) > MAX_RENDERED_ROWS:
                lines.append(
                    f"Only the first {MAX_RENDERED_ROWS} of {len(results)} rows "
                    f"are shown above. Rank or filter the rest in "
                    f"python_execute."
                )

        # Predictions themselves go in the metadata so the findings ledger
        # records the numbers rather than having to re-parse the table.
        metadata: dict[str, Any] = {
            "num_molecules": len(results),
            "properties": columns,
            "predictions": {
                result["smiles"]: result.get("properties", {})
                for result in results
            },
            "invalid_smiles": invalid,
        }
        if csv_ref:
            metadata["csv_ref"] = csv_ref
        if origin:
            metadata["smiles_origin"] = origin

        return ToolResult.text("\n".join(lines), metadata=metadata)

    async def _store_csv(
        self,
        results: list[dict[str, Any]],
        columns: list[str],
        description: str | None,
    ) -> str | None:
        """Store the full results as CSV, returning its reference.

        Returns None when storage is unavailable -- the table is still rendered,
        so a missing store degrades the answer rather than failing the call.
        """
        if self._storage is None:
            return None

        buffer = io.StringIO()
        # csv.writer defaults to CRLF, which is correct for the format and wrong
        # for the only consumer this file has: the sandbox has no `csv` module,
        # so the code that reads it back splits on "\n" by hand and finds a
        # stray "\r" welded to the last field of every row. That turns the last
        # column into a string and the comparison against a threshold into a
        # TypeError, a long way from here.
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["smiles", *columns])
        for result in results:
            values = result.get("properties", {})
            writer.writerow(
                [result["smiles"], *(values.get(name, "") for name in columns)]
            )

        try:
            return await self._storage.store(
                data_type="csv",
                content=buffer.getvalue().encode("utf-8"),
                metadata={
                    "source": "admet_predict",
                    "num_molecules": len(results),
                    "properties": columns,
                },
                description=description or "ADMET predictions",
            )
        except Exception:
            logger.exception("Failed to store the ADMET results CSV")
            return None

    @staticmethod
    def _format_value(value: Any) -> str:
        """Format a prediction for display, at decision-making precision.

        Three significant figures used to be enough, on the theory that nobody
        reads the fourth. They do: a task is scored on whether a property moved
        by at least a stated amount, and the agent computes that from this
        table. On one lost task a value of 0.348979 printed as 0.349 against a
        baseline printing as 0.449, which reads as an improvement of exactly
        0.100 against a 0.1 threshold -- while the real improvement was 0.0998
        and the grader scored it as a miss. The displayed number has to support
        the subtraction that will be done with it.
        """
        if value is None or value == "":
            return "-"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)[:8]
        if abs(number) >= 100_000 or (number != 0 and abs(number) < 0.001):
            return f"{number:.3e}"
        return f"{number:.{VALUE_PRECISION}g}"

    @staticmethod
    def _match_baselines(
        baselines: dict[str, Any], columns: list[str]
    ) -> tuple[dict[str, float], list[str]]:
        """Resolve baseline keys against the columns actually returned.

        A brief names properties the way a chemist does ("herg", "ppb") and the
        ensemble returns them the way TDC does ("hERG", "PPBR_AZ"), so the match
        is case-insensitive and allows the dataset suffix to be left off.

        A key matching more than one column is left unmatched rather than
        resolved to the first: with the full panel requested, "clearance" is
        both the hepatocyte and the microsome assay, and picking one silently
        would attribute a baseline to the wrong property. An unmatched key is
        reported rather than dropped for the same reason -- a baseline that did
        not apply is worse than no baseline at all.
        """
        by_lower = {column.lower(): column for column in columns}
        resolved: dict[str, float] = {}
        unmatched: list[str] = []

        for key, value in (baselines or {}).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                unmatched.append(str(key))
                continue
            name = str(key).strip()
            lowered = name.lower()
            column = by_lower.get(lowered)
            if column is None:
                prefixed = [
                    original
                    for lower, original in by_lower.items()
                    if lower.startswith(lowered)
                ]
                column = prefixed[0] if len(prefixed) == 1 else None
            if column is None:
                unmatched.append(name)
            else:
                resolved[column] = float(value)

        return resolved, unmatched

    @classmethod
    def _render_single_deltas(
        cls,
        result: dict[str, Any],
        baselines: dict[str, float],
        by_name: dict[str, dict[str, Any]],
    ) -> list[str]:
        """Render one molecule's change from baseline as a labelled list."""
        lines = ["", "Change from baseline (value - baseline):"]
        values = result.get("properties", {})
        for column, baseline in baselines.items():
            value = values.get(column)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            label = by_name.get(column, {}).get("label", column)
            delta = float(value) - baseline
            lines.append(
                f"- {label}: {cls._format_value(value)} "
                f"vs {cls._format_value(baseline)} "
                f"({delta:+.{VALUE_PRECISION}g})"
            )
        return lines

    @classmethod
    def _render_deltas(
        cls,
        results: list[dict[str, Any]],
        baselines: dict[str, float],
        by_name: dict[str, dict[str, Any]],
    ) -> list[str]:
        """Render the change from baseline, which is what is actually scored.

        An optimisation brief states thresholds on *movement*, not on values, so
        the subtraction belongs next to the numbers rather than in the agent's
        head -- where, done against a rounded table, it has already cost a task.
        """
        columns = list(baselines)
        headers = [by_name.get(name, {}).get("abbrev", name) for name in columns]
        shown = results[:MAX_RENDERED_ROWS]

        rows: list[list[str]] = []
        for result in shown:
            values = result.get("properties", {})
            smiles = result["smiles"]
            if len(smiles) > SMILES_COLUMN_WIDTH:
                smiles = smiles[: SMILES_COLUMN_WIDTH - 1] + "~"
            cells = [smiles]
            for column in columns:
                value = values.get(column)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    delta = float(value) - baselines[column]
                    cells.append(f"{delta:+.{VALUE_PRECISION}g}")
                else:
                    cells.append("-")
            rows.append(cells)

        widths = [len(header) for header in ["molecule", *headers]]
        for row in rows:
            for index, cell in enumerate(row):
                widths[index] = max(widths[index], len(cell))

        def line(cells: list[str]) -> str:
            return "  ".join(
                cell.ljust(widths[index]) if index == 0 else cell.rjust(widths[index])
                for index, cell in enumerate(cells)
            )

        out = [
            "",
            "Change from baseline (value - baseline):",
            "",
            line(["molecule", *headers]),
            "  ".join("-" * width for width in widths),
        ]
        out.extend(line(row) for row in rows)
        out.append("")
        out.append(
            "A brief states its thresholds on this change, not on the value. "
            "Check the direction each property is allowed to move: a tolerance "
            "written as an increase permits any decrease, and vice versa."
        )
        return out

    @classmethod
    def _render_single(
        cls,
        result: dict[str, Any],
        columns: list[str],
        by_name: dict[str, dict[str, Any]],
    ) -> list[str]:
        """Render one molecule as a labelled list, as molecule_info does."""
        lines = [f"ADMET predictions for {result['smiles']}:"]
        percentiles = result.get("percentiles") or {}
        for name in columns:
            info = by_name.get(name, {})
            value = result.get("properties", {}).get(name)
            if value is None:
                continue
            units = f" {info['units']}" if info.get("units") else ""
            line = f"- {info.get('label', name)}: {cls._format_value(value)}{units}"
            if info.get("direction") in ("lower", "higher"):
                line += f" ({info['direction']} is better)"
            percentile = percentiles.get(name)
            if percentile is not None:
                line += (
                    f"; {cls._format_value(percentile)}th percentile among "
                    f"approved drugs"
                )
            lines.append(line)
        return lines

    @classmethod
    def _render_table(
        cls,
        results: list[dict[str, Any]],
        columns: list[str],
        by_name: dict[str, dict[str, Any]],
    ) -> list[str]:
        """Render many molecules as a fixed-width table."""
        headers = [by_name.get(name, {}).get("abbrev", name) for name in columns]
        shown = results[:MAX_RENDERED_ROWS]

        rows: list[list[str]] = []
        for result in shown:
            values = result.get("properties", {})
            smiles = result["smiles"]
            if len(smiles) > SMILES_COLUMN_WIDTH:
                smiles = smiles[: SMILES_COLUMN_WIDTH - 1] + "~"
            rows.append(
                [smiles, *(cls._format_value(values.get(name)) for name in columns)]
            )

        widths = [len(header) for header in ["molecule", *headers]]
        for row in rows:
            for index, cell in enumerate(row):
                widths[index] = max(widths[index], len(cell))

        def line(cells: list[str]) -> str:
            return "  ".join(
                cell.ljust(widths[index]) if index == 0 else cell.rjust(widths[index])
                for index, cell in enumerate(cells)
            )

        out = [
            f"ADMET predictions for {len(results)} molecules:",
            "",
            line(["molecule", *headers]),
            "  ".join("-" * width for width in widths),
        ]
        out.extend(line(row) for row in rows)
        return out
