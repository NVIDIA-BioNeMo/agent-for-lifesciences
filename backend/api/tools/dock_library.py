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

"""Dock a compound library into one receptor, in one call.

``vina_dock`` docks one ligand and refuses a multi-record SDF, so a 1388-compound
DEL set is 1388 tool calls -- past any budget and most patience. This tool takes
the library instead, embeds each compound once, docks them with bounded
concurrency and stores the poses as a set, which is the input a pharmacophore is
built from.

Four decisions worth stating:

**One request for the whole batch, because that is what Uni-Dock is for.**
The engine only touches the GPU in batch mode, so the per-ligand endpoint
submits a ``--gpu_batch`` of exactly one and pays receptor preparation and GPU
context setup for every compound. Measured on the CACHE #7 PGK receptor with
DEL-sized ligands in November 2026, that came to a mean of 187 seconds per
compound and a worst case of 622 -- days for 1388 compounds against two
receptors. This calls ``/dock-library`` instead, where the receptor is prepared
once and the library goes into a single invocation.

**Step-driven BackgroundTool over a stateless 2-GPU Vina HPA.**
``services/vina`` stays completely stateless (preserving horizontal
autoscaling across GPU replicas) while :class:`DockLibraryTool` implements
the step-based :class:`~api.tools.base.BackgroundTool` contract
(``step_based = True``). ``submit()`` validates inputs upfront (<100 ms) and
writes a compact JSON manifest; :class:`~api.jobs.reconciler.JobReconciler`
dispatches 2 concurrent 64-ligand chunks per step directly to
``POST /dock-library`` (with deterministic ``sha256(canonical_smiles)``
conformer seeding inside Vina), checkpoints completed chunk shards after every
step, and calls ``collect()`` once to merge poses, run batched PoseBusters
validation, store ``poses_ref``/``scores_ref``/``pdbqt_ref``, and delete the
temporary shards. This removes the old 150-compound ceiling so full DEL
libraries (e.g. 1,388+ compounds) run in one non-blocking call. When no
``JobManager`` is bound (offline evals and direct unit tests), ``execute()``
falls back to synchronous chunked execution.

**The box is sized from the ligands, not inherited.** The selectivity
workflow's 16 A box was measured on BET probes that span about 12 A. DEL
compounds average 634 Da and their docked poses span 14.5 to 19.0 A, and
``api.graph.workflows.selectivity`` says in as many words that below the
ligand's own span the box stops being a search region and becomes a restraint.
Measured on this library in November 2026: at 16 A one compound scored -1.21
against PGK1, which is not a score but a failure to place, and widening to 22 A
moved another's PGK2 affinity from -6.66 to -9.20. So the default is computed
from the widest ligand in the set and the number used is recorded.

**One conformer per compound, generated once.** Two embeddings of one SMILES
are two different molecules to a docking search, so a compound docked into two
receptors must be docked from the same conformer or the difference between the
two scores is partly the difference between two conformers.

**A compound that fails is recorded, not raised.** A library loses some
compounds to embedding or preparation, and a run that aborts on the first is a
run that never finishes. Failures come back named, with their reason.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import csv
import io
import json
import logging
import os
import time
from typing import Any, Optional

from api.storage.records import RECORD_SEPARATOR
from api.storage.service import ArtifactNotFoundError, InvalidReferenceError

from .base import (
    BackgroundSubmitError,
    BackgroundTool,
    DataIOCategory,
    JobPoll,
    JobStep,
    SubmittedJob,
    ToolResult,
)

logger = logging.getLogger(__name__)

#: Ligands dispatched per POST /dock-library request, matching
#: UNIDOCK_LIBRARY_CHUNK = 64 in services/vina/app/docking.py.
CHUNK_SIZE = 64

#: Smaller chunk sizes when docking falls back to CPU AutoDock Vina
#: (AD4 / hydrate / --flex side chains), so each chunk completes well inside
#: DOCK_TIMEOUT and checkpoints progress incrementally.
CPU_CHUNK_SIZE = 8
CPU_FLEX_CHUNK_SIZE = 4

#: Concurrent /dock-library chunk requests dispatched per reconciler step,
#: matching the stateless 2-GPU Vina HPA (maxReplicas: 2).
STEP_CONCURRENCY = 2

#: Dispatch one chunk at a time on CPU Vina so concurrent processes do not
#: oversubscribe host cores and thrash each other into ReadTimeout.
CPU_STEP_CONCURRENCY = 1

#: Headroom below DOCK_TIMEOUT passed as vina's ``timeout_s`` so the engine
#: kills its own subprocess cleanly and returns structured errors before the
#: HTTP client hits ReadTimeout and orphans a long-running CPU process.
VINA_SUBPROCESS_TIMEOUT_MARGIN_S = 60

#: Default cubic search box edge when box_size is omitted in async SMILES runs
#: (where 3D embedding happens inside the Vina worker rather than at submit).
DEFAULT_ASYNC_BOX_A = 22.0

#: Maximum ligands sent to services/rdkit POST /pose-validate per batch
#: (small batches keep per-request latency predictable under CPU limits).
POSEBUSTERS_BATCH_SIZE = 50

#: Maximum affinity-ranked poses validated with PoseBusters during library
#: collection (overridable via AEVOM_DOCK_POSEBUSTERS_MAX). Covers all top_hits
#: and 100% of libraries <= 200 compounds without stalling large screens.
POSEBUSTERS_MAX_COMPOUNDS = 200

#: Per-batch HTTP timeout and overall wall-clock budget for PoseBusters during
#: DockLibraryTool.collect().
POSEBUSTERS_BATCH_TIMEOUT_S = 45.0
POSEBUSTERS_TOTAL_BUDGET_S = 60.0

#: Reserve the top 5% of progress fraction for collect()/finalization so jobs
#: never display 100% while outputs are still being validated and stored.
CHUNK_PROGRESS_MAX_FRACTION = 0.95

#: Uniformly sampled docked poses exposed per completed chunk for live Mol* preview
#: (always includes the chunk's best-scoring compound + uniformly spaced ligands).
PREVIEW_SAMPLES_PER_CHUNK = 6

#: Client/server safety cap on live preview frame history across a full library.
MAX_PREVIEW_FRAMES = 500

#: Concurrent embedding requests to the rdkit service (used only in sync
#: fallback execute() when no JobManager is present).
CONCURRENCY = 4

#: Maximum cached 3D conformers kept per DockLibraryTool instance (~4-6 KB each).
#: Covers multiple full DEL libraries while keeping memory strictly bounded.
CONFORMER_CACHE_MAX = 4096

#: Box padding over the ligands' span, so a ligand can rotate inside it.
BOX_PADDING_A = 6.0
MIN_BOX_A = 16.0
#: Uni-Dock's GPU grid buffer holds 81 points per side at 0.375 A spacing, so a
#: 30 A box is the ceiling and 30.5 A is refused by the device. Measured in
#: November 2026; see UNIDOCK_MAX_BOX_DIMENSION in services/vina/app/docking.py.
MAX_BOX_A = 30.0

DOCK_TIMEOUT = 900.0
EMBED_TIMEOUT = 120.0


#: Record separator of an SDF, with the newline that terminates it. Splitting on
#: the bare ``$$$$`` and then stripping each piece looks equivalent and is not: a
#: molblock's first line is its *title*, which is usually empty, so stripping
#: removes it and shifts the counts line up one. The file still looks like an SDF
#: and no longer parses as one.
SDF_SEPARATOR = "$$$$\n"


def join_sdf_records(blocks: list[str]) -> str:
    """Several molblocks as one multi-record SDF."""
    return "".join(b.rstrip("\n") + "\n" + SDF_SEPARATOR for b in blocks)


def split_sdf_records(text: str) -> list[str]:
    """The molblocks of a multi-record SDF, each with its title line intact."""
    return [part for part in text.split(SDF_SEPARATOR) if part.strip()]


def stamp_sdf_title(sdf: str, title: str) -> str:
    """Write ``title`` on line 1 of an SDF molblock without shifting the counts line."""
    if not sdf:
        return sdf
    clean = " ".join(str(title or "").splitlines()).strip()
    normalized = sdf.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if len(lines) < 4:
        return sdf
    lines[0] = clean
    return "\n".join(lines)


def sample_chunk_poses(
    chunk_results: list[dict[str, Any]],
    chunk_index: int,
    *,
    max_samples: int = PREVIEW_SAMPLES_PER_CHUNK,
) -> list[dict[str, Any]]:
    """Deterministically sample up to ``max_samples`` poses from a completed chunk.

    Always picks the chunk's lowest-affinity (best) compound first, then fills
    the remaining slots with uniformly spaced indices across the chunk so the
    live preview represents the full chemical breadth of the library.
    """
    if max_samples <= 0 or not chunk_results:
        return []
    valid = [
        row
        for row in chunk_results
        if row.get("poses") and row["poses"][0].get("sdf")
    ]
    n = len(valid)
    if n == 0:
        return []

    best_idx = min(
        range(n),
        key=lambda i: (float(valid[i]["affinity_kcal_mol"]), i),
    )
    others = [i for i in range(n) if i != best_idx]
    need = min(max_samples - 1, len(others))
    chosen: list[int] = [best_idx]
    if need == len(others):
        chosen.extend(others)
    elif need == 1:
        chosen.append(others[len(others) // 2])
    elif need > 1:
        span = len(others) - 1
        seen: set[int] = {best_idx}
        for k in range(need):
            pos = round(k * span / (need - 1))
            idx = others[pos]
            if idx not in seen:
                chosen.append(idx)
                seen.add(idx)

    sampled: list[dict[str, Any]] = []
    for idx in chosen:
        row = valid[idx]
        top_pose = row["poses"][0]
        entry: dict[str, Any] = {
            "compound": str(row["compound"]),
            "smiles": row.get("smiles"),
            "affinity_kcal_mol": round(float(row["affinity_kcal_mol"]), 3),
            "chunk_index": int(chunk_index),
            "is_chunk_best": idx == best_idx,
            "sdf": stamp_sdf_title(str(top_pose["sdf"]), str(row["compound"])),
        }
        if top_pose.get("rotatable_bonds") is not None:
            entry["rotatable_bonds"] = int(top_pose["rotatable_bonds"])
        sampled.append(entry)
    return sampled


def box_for_spans(spans: list[float]) -> float:
    """The box this library needs, from the median span rather than the widest.

    The median, and this is the correction that matters. An embedded conformer
    is not a bound one: RDKit hands back an extended arrangement, and a DEL
    compound with 28 rotatable bonds extends past 30 A while its docked pose
    spans 14 to 19. Sizing on the widest free conformer therefore asked for a
    35 A box for a pocket that needs 22, and 35 A is past what the GPU grid
    buffer holds -- so a single floppy outlier failed every compound in the
    batch with a CUDA error. The median is robust to that tail.
    """
    if not spans:
        return MIN_BOX_A
    ordered = sorted(spans)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )
    return round(float(min(max(median + BOX_PADDING_A, MIN_BOX_A), MAX_BOX_A)), 1)


#: Column names a library's SMILES and names are looked for under, lowercased.
#: Tried in order, so an explicit 'smiles' beats a 'canonical_smiles' beside it.
SMILES_COLUMNS = ("smiles", "canonical_smiles", "smi", "structure")
NAME_COLUMNS = ("name", "compound", "compound_id", "id", "molecule", "title")


class LibraryError(ValueError):
    """The library table could not be read; the message names the fix."""


def _pick_column(header: list[str], wanted: Optional[str],
                 candidates: tuple[str, ...], role: str) -> Optional[str]:
    """The column to read, by name or by convention."""
    if wanted:
        for column in header:
            if column.strip().lower() == wanted.strip().lower():
                return column
        raise LibraryError(
            f"The library has no column '{wanted}'. Its columns are "
            f"{', '.join(header)}."
        )
    by_lower = {c.strip().lower(): c for c in header}
    for candidate in candidates:
        if candidate in by_lower:
            return by_lower[candidate]
    if role == "smiles":
        raise LibraryError(
            "No SMILES column was found in the library. Its columns are "
            f"{', '.join(header)}; name the right one as smiles_column."
        )
    return None


def library_rows(
    text: str,
    *,
    smiles_column: Optional[str] = None,
    names_column: Optional[str] = None,
    sort_by: Optional[str] = None,
    ascending: bool = False,
    offset: int = 0,
    limit: Optional[int] = None,
) -> list[tuple[str, str]]:
    """``(name, smiles)`` per row of a stored library table.

    Reading the table here rather than having the model retype its rows is the
    point: a SMILES list copied out of another tool's printout is silently
    short whenever that printout was truncated, and nothing downstream can tell
    a short library from a small one.
    """
    import csv
    import io

    if offset < 0:
        raise LibraryError(f"offset must be >= 0 (got {offset}).")

    reader = csv.DictReader(io.StringIO(text))
    header = list(reader.fieldnames or [])
    if not header:
        raise LibraryError("The library table has no header row.")
    smiles_key = _pick_column(header, smiles_column, SMILES_COLUMNS, "smiles")
    name_key = _pick_column(header, names_column, NAME_COLUMNS, "name")
    rows = [row for row in reader if (row.get(smiles_key) or "").strip()]
    if not rows:
        raise LibraryError(
            f"No row of the library has a value in '{smiles_key}'."
        )

    if sort_by:
        sort_key = _pick_column(header, sort_by, (), "sort")
        def rank(row: dict[str, str]) -> float:
            try:
                return float(row.get(sort_key) or "nan")
            except ValueError:
                return float("nan")
        # A row whose sort column is not a number sorts last either way rather
        # than raising: a library with one blank cell is still dockable.
        numbered = [(rank(row), row) for row in rows]
        finite = [(v, r) for v, r in numbered if v == v]
        blank = [r for v, r in numbered if v != v]
        finite.sort(key=lambda pair: pair[0], reverse=not ascending)
        rows = [r for _, r in finite] + blank

    if offset:
        if offset >= len(rows):
            raise LibraryError(
                f"offset {offset} is past the end of the library "
                f"({len(rows)} compounds)."
            )
        rows = rows[offset:]

    if limit is not None:
        rows = rows[:limit]
    return [
        (
            (row.get(name_key) or "").strip() if name_key else "",
            (row[smiles_key] or "").strip(),
        )
        for row in rows
    ]


#: A docking box with fewer receptor heavy atoms than this is reported as
#: suspect; one with none is refused. A 20 A box over a real pocket holds
#: several hundred, so this is far below anything a pocket produces and only
#: catches a box that is somewhere else entirely.
MIN_BOX_ATOMS = 20


def pdb_heavy_atoms(pdb_text: str) -> list[tuple[float, float, float]]:
    """Heavy-atom coordinates of a PDB, read off the columns.

    By column rather than through a parser because this runs in the api
    container, which has neither RDKit nor Biopython's C extensions in the hot
    path; the fixed-width ATOM record is the whole specification needed here.
    """
    points: list[tuple[float, float, float]] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        element = line[76:78].strip() or line[12:16].strip()[:1]
        if element.upper() == "H":
            continue
        try:
            points.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
        except ValueError:
            continue
    return points


def box_occupancy(
    points: list[tuple[float, float, float]],
    center: tuple[float, float, float],
    box: float,
) -> dict[str, Any]:
    """What the docking box actually contains, and where the receptor is.

    The guard this exists for: a box taken from one structure's ligand and
    applied to another structure's receptor sits in empty space, and docking
    into empty space returns a score of zero for every compound rather than an
    error. Counting the receptor atoms inside the box costs nothing and turns
    that into a refusal with the distance that explains it.
    """
    half = box / 2.0
    inside = 0
    nearest = float("inf")
    for x, y, z in points:
        dx, dy, dz = x - center[0], y - center[1], z - center[2]
        if abs(dx) <= half and abs(dy) <= half and abs(dz) <= half:
            inside += 1
        nearest = min(nearest, (dx * dx + dy * dy + dz * dz) ** 0.5)
    extent = {
        axis: (
            round(min(p[i] for p in points), 1),
            round(max(p[i] for p in points), 1),
        )
        for i, axis in enumerate("xyz")
    } if points else {}
    return {
        "atoms": len(points),
        "inside": inside,
        "nearest_a": None if nearest == float("inf") else round(nearest, 1),
        "extent": extent,
    }


def empty_box_message(
    receptor_ref: str,
    center: tuple[float, float, float],
    box: float,
    occupancy: dict[str, Any],
) -> str:
    """Why this box cannot be docked into, and how to find the right one."""
    extent = occupancy["extent"]
    where = "; ".join(
        f"{axis} {extent[axis][0]} to {extent[axis][1]}" for axis in "xyz"
    ) if extent else "unknown"
    return (
        f"The {box:g} A box centred on ({center[0]:.2f}, {center[1]:.2f}, "
        f"{center[2]:.2f}) contains no atom of {receptor_ref}, so there is "
        "nothing there to dock into and every compound would score 0.00.\n\n"
        f"The nearest receptor atom is {occupancy['nearest_a']} A away, and "
        f"{receptor_ref} spans {where}.\n\n"
        "A centre this far out is almost always taken from a different "
        "structure than the receptor, or averaged over several copies of a "
        "ligand in different chains. Take it from this receptor: the centroid "
        "of its bound ligand, or of the pocket residues, in its own frame."
    )


def sdf_span(sdf: str) -> float:
    """Longest distance between two heavy atoms of an SDF's first record.

    Read off the molblock's own atom block rather than through RDKit, because
    this runs in the api container where RDKit is not installed.
    """
    lines = sdf.splitlines()
    if len(lines) < 4:
        return 0.0
    try:
        count = int(lines[3][0:3])
    except (ValueError, IndexError):
        return 0.0
    points: list[tuple[float, float, float]] = []
    for line in lines[4:4 + count]:
        try:
            x, y, z = float(line[0:10]), float(line[10:20]), float(line[20:30])
        except (ValueError, IndexError):
            continue
        if line[31:34].strip() != "H":
            points.append((x, y, z))
    if len(points) < 2:
        return 0.0
    best = 0.0
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
            best = max(best, d)
    return round(best, 1)


class _InflightEmbed:
    """Tracks one shared in-flight RDKit embed task and its active waiters."""

    __slots__ = ("task", "waiters")

    def __init__(self, task: asyncio.Task[str]) -> None:
        self.task = task
        self.waiters = 0


def _check_unique_names(
    names: list[str], *, names_column: Optional[str] = None
) -> None:
    """Reject duplicate compound names upfront before spending docking compute."""
    counts: dict[str, int] = {}
    duplicates: list[str] = []
    for name in names:
        counts[name] = counts.get(name, 0) + 1
        if counts[name] == 2:
            duplicates.append(name)
    if not duplicates:
        return
    examples = ", ".join(repr(item) for item in duplicates[:5])
    if names_column:
        hint = (
            f" Column '{names_column}' appears to hold repeated values (e.g. a "
            "read count or class label); omit names_column to auto-assign unique "
            "IDs (cmp0001, cmp0002, ...) or specify a unique identifier column."
        )
    else:
        hint = (
            " Ensure every compound has a unique name, or omit 'names' to "
            "auto-assign unique IDs (cmp0001, cmp0002, ...)."
        )
    raise LibraryError(
        f"Duplicate compound names ({len(duplicates)} duplicate value(s), "
        f"e.g. {examples}). Compound names must be unique so scores and poses "
        f"stay 1:1.{hint}"
    )


def _posebusters_max_compounds() -> int:
    raw = os.environ.get("AEVOM_DOCK_POSEBUSTERS_MAX", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return POSEBUSTERS_MAX_COMPOUNDS


async def _validate_poses_batched(
    receptor_pdb: str,
    results: list[dict[str, Any]],
    *,
    max_compounds: Optional[int] = None,
    batch_size: int = POSEBUSTERS_BATCH_SIZE,
    batch_timeout_s: float = POSEBUSTERS_BATCH_TIMEOUT_S,
    total_budget_s: float = POSEBUSTERS_TOTAL_BUDGET_S,
) -> Optional[dict[str, Any]]:
    """Run bounded, fast-mode PoseBusters validation on top-ranked poses.

    Validates up to ``max_compounds`` (default 200) top-affinity poses in small
    batches with ``include_energy_ratio=False``, a total wall-clock budget, and
    a circuit breaker so RDKit stalls can never block library collection.
    """
    from .pose_validation import validate_docked_poses

    eligible = [
        {
            "name": row["compound"],
            "sdf": row["poses"][0]["sdf"],
            "template_smiles": row.get("smiles"),
        }
        for row in results
        if row.get("poses") and row["poses"][0].get("sdf")
    ]
    if not eligible:
        return None

    cap = _posebusters_max_compounds() if max_compounds is None else max(0, int(max_compounds))
    if cap == 0:
        return None
    total_docked = len(eligible)
    pb_ligands = eligible[:cap]
    scope = "all" if len(pb_ligands) == total_docked else f"top_{len(pb_ligands)}"

    all_vrows: list[dict[str, Any]] = []
    total = 0
    passed = 0
    failed = 0
    any_ok = False
    truncated = False
    deadline = time.monotonic() + max(5.0, float(total_budget_s))
    step_size = max(1, int(batch_size))
    n_batches = (len(pb_ligands) + step_size - 1) // step_size

    for batch_idx, start in enumerate(range(0, len(pb_ligands), step_size), start=1):
        remaining = deadline - time.monotonic()
        if remaining <= 2.0:
            truncated = True
            logger.warning(
                "PoseBusters wall-clock budget (%.0fs) exhausted before batch %d/%d; "
                "finalizing with %d validated pose(s)",
                total_budget_s,
                batch_idx,
                n_batches,
                total,
            )
            break

        chunk = pb_ligands[start : start + step_size]
        req_timeout = min(float(batch_timeout_s), remaining)
        resp = await validate_docked_poses(
            receptor_pdb,
            chunk,
            timeout=req_timeout,
            include_energy_ratio=False,
        )
        if not resp:
            truncated = True
            logger.warning(
                "PoseBusters batch %d/%d failed or timed out; tripping circuit "
                "breaker and skipping remaining %d pose(s)",
                batch_idx,
                n_batches,
                len(pb_ligands) - start,
            )
            break
        any_ok = True
        chunk_rows = list(resp.get("results") or [])
        all_vrows.extend(chunk_rows)
        total += int(resp.get("total", len(chunk_rows)))
        passed += int(resp.get("passed", 0))
        failed += int(resp.get("failed", 0))
        if resp.get("truncated"):
            truncated = True
            logger.warning(
                "PoseBusters batch %d/%d hit server deadline; finalizing with %d validated pose(s)",
                batch_idx,
                n_batches,
                total,
            )
            break

    if not any_ok:
        return None

    pb_by_name = {
        str(vrow["name"]): vrow for vrow in all_vrows if vrow.get("name")
    }
    for row in results:
        vrow = pb_by_name.get(row["compound"])
        if vrow:
            row["pose_validation"] = vrow

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "total_docked": total_docked,
        "mode": "fast",
        "scope": scope,
        "truncated": truncated,
        "results": all_vrows,
    }


def _extract_dock_params(arguments: dict[str, Any]) -> dict[str, Any]:
    """Normalize Vina/Uni-Dock parameters shared by submit, step, and execute."""
    hydrate = bool(arguments.get("hydrate", False))
    scoring = arguments.get("scoring", "vina")
    params: dict[str, Any] = {
        "exhaustiveness": int(arguments.get("exhaustiveness", 32)),
        "num_modes": int(arguments.get("num_modes", 1)),
        "remove_water": bool(arguments.get("remove_water", False)),
        "remove_heteroatoms": bool(arguments.get("remove_heteroatoms", True)),
        "scoring": "ad4" if hydrate else scoring,
        "hydrate": hydrate,
        "flex_residues": list(arguments.get("flex_residues") or []),
        "ph": float(arguments.get("ph", 7.4)),
        "ionize": bool(arguments.get("ionize", True)),
        "enumerate_states": bool(arguments.get("enumerate_states", False)),
        "max_states": int(arguments.get("max_states", 4)),
        "seed": int(arguments.get("seed", 42)),
        "search_mode": arguments.get("search_mode"),
    }
    return params


def _requires_cpu_vina(params: dict[str, Any]) -> bool:
    """Mirror services/vina's CPU-only routing rule (AD4, hydrate, or --flex)."""
    return (
        bool(params.get("flex_residues"))
        or bool(params.get("hydrate"))
        or params.get("scoring") == "ad4"
    )


def _chunk_size_for_params(params: dict[str, Any]) -> int:
    """Chunk size tuned to the docking backend (64 for Uni-Dock GPU, 4-8 for CPU Vina)."""
    if params.get("flex_residues"):
        return min(CPU_FLEX_CHUNK_SIZE, CHUNK_SIZE)
    if _requires_cpu_vina(params):
        return min(CPU_CHUNK_SIZE, CHUNK_SIZE)
    return CHUNK_SIZE


def _step_concurrency_for_params(params: dict[str, Any]) -> int:
    """Run 1 chunk at a time on CPU Vina to avoid multi-process core oversubscription."""
    if _requires_cpu_vina(params):
        return min(CPU_STEP_CONCURRENCY, STEP_CONCURRENCY)
    return STEP_CONCURRENCY


def _vina_subprocess_timeout_s() -> int:
    """Server-side engine timeout kept safely below the HTTP ReadTimeout."""
    return max(60, int(DOCK_TIMEOUT) - VINA_SUBPROCESS_TIMEOUT_MARGIN_S)


def _format_chunk_error(
    exc: Exception,
    *,
    timeout_s: float = DOCK_TIMEOUT,
    cpu_fallback: bool = False,
) -> str:
    """Format a chunk exception so blank-message errors like httpx.ReadTimeout are diagnostic."""
    import httpx

    exc_type = type(exc).__name__
    detail = str(exc).strip()
    if isinstance(exc, httpx.TimeoutException):
        base = f"{exc_type}: docking service timed out after {int(timeout_s)}s"
        if detail:
            base = f"{base} ({detail})"
        if cpu_fallback:
            base += (
                " [CPU Vina mode: flex_residues, hydrate, and scoring='ad4' run on CPU "
                "rather than GPU; consider rigid GPU pre-screening first, fewer "
                "flex_residues, or lower exhaustiveness]"
            )
        return base
    return f"{exc_type}: {detail}" if detail else exc_type


def _parse_dock_response(
    response: dict[str, Any],
    smiles_by_name: dict[str, Optional[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Parse one /dock-library JSON response into (results, failures)."""
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for row in response.get("results") or []:
        poses = [
            {
                "rank": int(p.get("rank", n + 1)),
                "affinity": float(p["affinity"]),
                "sdf": p.get("sdf"),
                "pdbqt": p.get("pdbqt") or "",
            }
            for n, p in enumerate(row.get("poses") or [])
            if p.get("affinity") is not None
        ]
        if not poses or row.get("best_affinity") is None:
            failures.append({
                "compound": row.get("name"),
                "stage": "dock",
                "error": "docking returned no score",
            })
            continue
        results.append({
            "compound": row["name"],
            "smiles": smiles_by_name.get(row["name"]),
            "affinity_kcal_mol": float(row["best_affinity"]),
            "rotatable_bonds": row.get("rotatable_bonds"),
            "poses": poses,
        })
    for row in response.get("errors") or []:
        failures.append({
            "compound": row.get("name"),
            "stage": "dock",
            "error": row.get("error") or "unknown",
        })
    return results, failures


class DockLibraryTool(BackgroundTool):
    """Dock a compound library into one receptor as a chunked background job."""

    def __init__(self) -> None:
        super().__init__()
        # Bounded LRU cache keyed by (rdkit_url, smiles) -> 3D SDF molblock
        # (used in synchronous fallback execute() when no JobManager is bound).
        self._conformer_cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._inflight_embeds: dict[tuple[str, str], _InflightEmbed] = {}
        self._embed_semaphore: Optional[asyncio.Semaphore] = None
        self._embed_loop: Optional[asyncio.AbstractEventLoop] = None

    @property
    def name(self) -> str:
        return "dock_library"

    @property
    def job_type(self) -> str:
        return "DockLib"

    @property
    def step_based(self) -> bool:
        return True

    @property
    def service_url(self) -> str:
        return os.environ.get("VINA_SERVICE_URL", "http://vina:8000")

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    @property
    def is_async(self) -> bool:
        return True

    @property
    def max_response_tokens(self) -> int:
        return 3000

    @property
    def summary_template(self) -> str:
        return "Docking a library into {receptor_pdb_ref}"

    def format_summary(self, arguments: dict) -> str:
        count = len(arguments.get("smiles") or arguments.get("ligand_sdf_refs") or [])
        return f"Docking {count or 'a'} compound(s) into {arguments.get('receptor_pdb_ref', 'a receptor')}"

    @property
    def rdkit_url(self) -> str:
        return os.environ.get("RDKIT_SERVICE_URL", "http://rdkit:8000").split(",")[0]

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": (
                    "Dock a compound library of any size into one receptor as a chunked "
                    "GPU background job (DockLib) with PoseBusters validation. Returns "
                    "immediately with a job_id; check progress and get poses_ref/scores_ref "
                    "via job_status(job_id=...) once when needed (not in a loop). Prefer "
                    "library_ref over inline smiles; names must be unique (omit names_column "
                    "to auto-assign cmp0001..). Default box: 22 A (clamped 16-30 A); "
                    "remove_water=false keeps curated waters."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "receptor_pdb_ref": {
                            "type": "string",
                            "description": "Receptor PDB reference.",
                            "x-aevom-reference": {"data_type": "pdb"},
                        },
                        "library_ref": {
                            "type": "string",
                            "description": "Stored CSV library (full table supported in one job).",
                            "x-aevom-reference": {"data_type": "csv"},
                        },
                        "smiles_column": {"type": "string", "description": "SMILES column (auto-inferred)."},
                        "names_column": {
                            "type": "string",
                            "description": "Unique compound ID column (never a count/score column; omit for cmp0001..).",
                        },
                        "sort_by": {"type": "string", "description": "Numeric column to sort library_ref by."},
                        "ascending": {"type": "boolean", "default": False, "description": "Sort direction for sort_by."},
                        "offset": {"type": "integer", "minimum": 0, "default": 0, "description": "0-based row offset after sort_by."},
                        "max_compounds": {"type": "integer", "minimum": 1, "description": "Optional row limit (omit for full library)."},
                        "smiles": {"type": "array", "items": {"type": "string"}, "description": "Inline SMILES list (prefer library_ref for files)."},
                        "ligand_sdf_refs": {"type": "array", "items": {"type": "string"}, "description": "Pre-embedded SDF references (supports 'sdf_id:N')."},
                        "names": {"type": "array", "items": {"type": "string"}, "description": "Unique compound names matching smiles/ligand_sdf_refs."},
                        "center_x": {"type": "number", "description": "Pocket center X (A)."},
                        "center_y": {"type": "number", "description": "Pocket center Y (A)."},
                        "center_z": {"type": "number", "description": "Pocket center Z (A)."},
                        "box_size": {
                            "type": "number",
                            "minimum": MIN_BOX_A,
                            "maximum": MAX_BOX_A,
                            "description": f"Cubic box edge in A ([{MIN_BOX_A:g}, {MAX_BOX_A:g}], default 22 A).",
                        },
                        "exhaustiveness": {"type": "integer", "minimum": 1, "maximum": 64, "default": 32, "description": "Search effort (default 32)."},
                        "num_modes": {"type": "integer", "minimum": 1, "maximum": 20, "default": 1, "description": "Poses per compound (default 1)."},
                        "remove_water": {"type": "boolean", "default": False, "description": "Strip receptor waters (default false)."},
                        "remove_heteroatoms": {"type": "boolean", "default": True, "description": "Strip cofactors/ions (default true)."},
                        "scoring": {"type": "string", "enum": ["vina", "vinardo", "ad4"], "default": "vina", "description": "Scoring function ('ad4' when hydrate=true)."},
                        "hydrate": {"type": "boolean", "default": False, "description": "AD4 hydrated docking with W atoms/W.map."},
                        "flex_residues": {
                            "type": "array",
                            "items": {"type": "string"},
                            "maxItems": 8,
                            "description": (
                                "Flexible side chains (e.g. ['A:242']). Runs on CPU Vina "
                                "rather than GPU Uni-Dock; for large libraries (>20 ligands), "
                                "pre-screen rigid on GPU first then re-dock top hits with flex."
                            ),
                        },
                        "ph": {"type": "number", "minimum": 0.0, "maximum": 14.0, "default": 7.4, "description": "Protonation pH."},
                        "ionize": {"type": "boolean", "default": True, "description": "Apply dimorphite_dl pH prep."},
                        "enumerate_states": {"type": "boolean", "default": False, "description": "Dock multiple microstates (pH +/- 0.5)."},
                        "max_states": {"type": "integer", "minimum": 1, "maximum": 16, "default": 4, "description": "Max microstates per compound."},
                        "seed": {"type": "integer", "minimum": 0, "default": 42, "description": "Random seed (0 = random)."},
                        "search_mode": {"type": "string", "enum": ["fast", "balance", "detail"], "description": "Uni-Dock GPU preset."},
                        "description": {"type": "string", "description": "Label for stored poses."},
                    },
                    "required": ["receptor_pdb_ref", "center_x", "center_y", "center_z"],
                },
            },
        }

    async def _embed(self, smiles: str) -> str:
        """One conformer from the rdkit service."""
        import httpx

        async with httpx.AsyncClient(timeout=EMBED_TIMEOUT) as client:
            response = await client.post(
                f"{self.rdkit_url}/smiles-to-sdf",
                json={"smiles": smiles, "optimize": True},
            )
            response.raise_for_status()
            payload = response.json()
        if not payload.get("success") or not payload.get("sdf"):
            raise ValueError(payload.get("error") or "no conformer was generated")
        return payload["sdf"]

    def _ensure_embed_state(self) -> asyncio.Semaphore:
        """Return the event-loop-bound semaphore, resetting loop-scoped state if needed."""
        loop = asyncio.get_running_loop()
        if self._embed_loop is not loop or self._embed_semaphore is None:
            self._embed_loop = loop
            self._embed_semaphore = asyncio.Semaphore(CONCURRENCY)
            self._inflight_embeds.clear()
        return self._embed_semaphore

    async def _embed_cached(self, smiles: str) -> str:
        """Embed ``smiles`` once across concurrent and sequential calls.

        - Cache hits return the previously generated conformer immediately so
          multi-receptor comparisons dock from the identical conformer.
        - Concurrent calls requesting the same SMILES coalesce onto a single
          in-flight RDKit request via reference-counted shielding: cancelling
          one waiter does not abort the request for others, while cancelling
          every waiter cancels the underlying RDKit request cleanly.
        """
        key = (self.rdkit_url, smiles)
        cached = self._conformer_cache.get(key)
        if cached is not None:
            self._conformer_cache.move_to_end(key)
            return cached

        semaphore = self._ensure_embed_state()
        entry = self._inflight_embeds.get(key)
        if entry is None or entry.task.done():
            async def _run() -> str:
                try:
                    async with semaphore:
                        sdf = await self._embed(smiles)
                finally:
                    cur = self._inflight_embeds.get(key)
                    if cur is not None and cur.task is asyncio.current_task():
                        self._inflight_embeds.pop(key, None)
                self._conformer_cache[key] = sdf
                self._conformer_cache.move_to_end(key)
                while len(self._conformer_cache) > CONFORMER_CACHE_MAX:
                    self._conformer_cache.popitem(last=False)
                return sdf

            task = asyncio.create_task(_run())
            # Consume exceptions if all waiters leave before completion so
            # Python never emits "Task exception was never retrieved".
            task.add_done_callback(
                lambda t: None if t.cancelled() else t.exception()
            )
            entry = _InflightEmbed(task)
            self._inflight_embeds[key] = entry

        entry.waiters += 1
        try:
            return await asyncio.shield(entry.task)
        finally:
            entry.waiters -= 1
            if entry.waiters <= 0 and not entry.task.done():
                entry.task.cancel()
                if self._inflight_embeds.get(key) is entry:
                    self._inflight_embeds.pop(key, None)

    async def _library(self, arguments: dict[str, Any]) -> tuple[list[str], list[str]]:
        """``(names, smiles)`` read out of ``library_ref``'s table."""
        reference = (arguments.get("library_ref") or "").strip()
        try:
            text = (await self._storage.retrieve(reference)).decode("utf-8", "replace")
        except (InvalidReferenceError, ArtifactNotFoundError):
            raise LibraryError(f"No library '{reference}' in this session.")

        limit = arguments.get("max_compounds")
        raw_offset = arguments.get("offset")
        offset = int(raw_offset) if raw_offset is not None else 0
        rows = library_rows(
            text,
            smiles_column=arguments.get("smiles_column"),
            names_column=arguments.get("names_column"),
            sort_by=arguments.get("sort_by"),
            ascending=bool(arguments.get("ascending", False)),
            offset=offset,
            limit=int(limit) if limit else None,
        )
        names = [
            name or f"cmp{offset + i + 1:04d}" for i, (name, _) in enumerate(rows)
        ]
        return names, [smiles for _, smiles in rows]

    async def _validate_inputs(
        self, arguments: dict[str, Any]
    ) -> tuple[str, str, list[float], list[dict[str, Any]]]:
        """Validate receptor, center, inputs, and unique names (<100 ms, no RDKit/Vina).

        Returns ``(receptor_ref, receptor_pdb, center, items)`` where each item is
        ``{"name": ..., "smiles": ...}`` or ``{"name": ..., "sdf_ref": ...}``.
        Raises ``LibraryError`` on invalid arguments or ``RuntimeError`` when
        storage is missing.
        """
        receptor_ref = (arguments.get("receptor_pdb_ref") or "").strip()
        library_ref = (arguments.get("library_ref") or "").strip()
        smiles = list(arguments.get("smiles") or [])
        refs = list(arguments.get("ligand_sdf_refs") or [])
        center = [
            arguments.get("center_x"),
            arguments.get("center_y"),
            arguments.get("center_z"),
        ]

        if not receptor_ref:
            raise LibraryError("receptor_pdb_ref is required.")
        given = [
            name
            for name, value in (
                ("library_ref", library_ref),
                ("smiles", smiles),
                ("ligand_sdf_refs", refs),
            )
            if value
        ]
        if not given:
            raise LibraryError(
                "Give the library as 'library_ref' (the stored table it arrived "
                "in), as 'smiles', or as 'ligand_sdf_refs'."
            )
        if len(given) > 1:
            raise LibraryError(
                f"Give one of {', '.join(given)}, not several; which conformer was "
                "docked has to be unambiguous."
            )
        if any(v is None for v in center):
            raise LibraryError(
                "center_x, center_y and center_z are required; they are the pocket "
                "the library is docked into."
            )
        raw_box = arguments.get("box_size")
        if raw_box is not None:
            try:
                box_val = float(raw_box)
            except (TypeError, ValueError) as exc:
                raise LibraryError(f"box_size must be a number (got {raw_box!r}).") from exc
            if box_val < MIN_BOX_A or box_val > MAX_BOX_A:
                raise LibraryError(
                    f"box_size {box_val:g} A is outside [{MIN_BOX_A:g}, {MAX_BOX_A:g}] A."
                )

        names = list(arguments.get("names") or [])
        if not library_ref and names:
            expected = len(smiles) or len(refs)
            if len(names) != expected:
                source_key = "smiles" if smiles else "ligand_sdf_refs"
                raise LibraryError(
                    f"Length mismatch: got {len(names)} names for {expected} "
                    f"{source_key}. A mismatch usually means an inline list was "
                    "truncated or corrupted; pass the stored table via library_ref "
                    "(with offset and max_compounds) or ensure names and compounds "
                    "have identical length."
                )
        if self._storage is None:
            raise RuntimeError("Storage is not available.")

        try:
            receptor = (await self._storage.retrieve(receptor_ref)).decode("utf-8")
        except (InvalidReferenceError, ArtifactNotFoundError):
            raise LibraryError(
                f"No receptor '{receptor_ref}' in this session. Use fetch_and_clean_pdb, "
                "prepare_receptor or crystal_waters to make one."
            )

        if library_ref:
            names, smiles = await self._library(arguments)
            _check_unique_names(names, names_column=arguments.get("names_column"))
            items = [{"name": n, "smiles": s} for n, s in zip(names, smiles)]
        elif smiles:
            default_names = [f"cmp{i + 1:04d}" for i in range(len(smiles))]
            resolved = [
                (str(names[i]).strip() if i < len(names) and str(names[i]).strip() else default_names[i])
                for i in range(len(smiles))
            ]
            _check_unique_names(resolved)
            items = [{"name": n, "smiles": s} for n, s in zip(resolved, smiles)]
        else:
            default_names = [f"cmp{i + 1:04d}" for i in range(len(refs))]
            resolved = [
                (str(names[i]).strip() if i < len(names) and str(names[i]).strip() else default_names[i])
                for i in range(len(refs))
            ]
            _check_unique_names(resolved)
            items = [{"name": n, "sdf_ref": r} for n, r in zip(resolved, refs)]

        return receptor_ref, receptor, [float(v) for v in center], items

    async def submit(self, arguments: dict[str, Any]) -> SubmittedJob:
        """Validate upfront (<100 ms), store chunk manifest, and return immediately."""
        from api.storage.records import retrieve_molecule

        try:
            receptor_ref, receptor, center, items = await self._validate_inputs(arguments)
        except LibraryError as exc:
            raise BackgroundSubmitError(str(exc), invalid_arguments=True) from exc
        except RuntimeError as exc:
            raise BackgroundSubmitError(str(exc), invalid_arguments=False) from exc

        # Determine search box size upfront without invoking RDKit for SMILES libraries.
        if arguments.get("box_size") is not None:
            box = float(arguments["box_size"])
        elif items and "sdf_ref" in items[0]:
            spans: list[float] = []
            for item in items[:CHUNK_SIZE]:
                try:
                    raw = await retrieve_molecule(self._storage, item["sdf_ref"])
                    sdf_text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                    sp = sdf_span(sdf_text)
                    if sp > 0:
                        spans.append(sp)
                except Exception:
                    continue
            box = box_for_spans(spans) if spans else DEFAULT_ASYNC_BOX_A
        else:
            box = DEFAULT_ASYNC_BOX_A

        site = (center[0], center[1], center[2])
        occupancy = box_occupancy(pdb_heavy_atoms(receptor), site, box)
        if occupancy["atoms"] and not occupancy["inside"]:
            raise BackgroundSubmitError(
                empty_box_message(receptor_ref, site, box, occupancy),
                invalid_arguments=True,
            )

        box_warnings: list[dict[str, str]] = []
        if occupancy["atoms"] and occupancy["inside"] < MIN_BOX_ATOMS:
            box_warnings.append({
                "code": "shallow_box",
                "message": (
                    f"Only {occupancy['inside']} receptor atom(s) lie inside the "
                    f"{box:g} A box, so most of it is solvent; scores may describe "
                    "a shallow site."
                ),
            })

        params = _extract_dock_params(arguments)
        cpu_fallback = _requires_cpu_vina(params)
        chunk_size = _chunk_size_for_params(params)
        chunks = [
            {"index": chunk_idx, "items": items[start : start + chunk_size]}
            for chunk_idx, start in enumerate(range(0, len(items), chunk_size))
        ]
        manifest = {
            "receptor_ref": receptor_ref,
            "center": center,
            "box_size": box,
            "occupancy": occupancy,
            "box_warnings": box_warnings,
            "params": params,
            "chunk_size": chunk_size,
            "cpu_fallback": cpu_fallback,
            "description": arguments.get("description") or "",
            "total_compounds": len(items),
            "chunks": chunks,
        }
        manifest_ref = await self._storage.store(
            data_type="json",
            content=json.dumps(manifest).encode("utf-8"),
            metadata={
                "source": "dock_library_manifest",
                "receptor_ref": receptor_ref,
                "ephemeral": True,
            },
            description=(
                f"DockLib manifest: {len(items)} compound(s) in "
                f"{len(chunks)} chunk(s) into {receptor_ref}"
            ),
        )
        total_chunks = len(chunks)
        progress = {
            "phase": "queued",
            "fraction": 0.0,
            "chunks_done": 0,
            "total_chunks": total_chunks,
            "chunk_count": total_chunks,
            "compounds_done": 0,
            "total_compounds": len(items),
            "docked": 0,
            "failed": 0,
            "receptor_ref": receptor_ref,
            "center": [float(v) for v in center],
            "box_size": box,
            "preview_count": 0,
            **({"warnings": box_warnings} if box_warnings else {}),
        }
        initial_checkpoint = {
            "manifest_ref": manifest_ref,
            "completed_chunks": {},
            "chunk_count": total_chunks,
            "chunks_stored": 0,
            "receptor_ref": receptor_ref,
            "center": [float(v) for v in center],
            "box_size": box,
            "preview_next_seq": 0,
        }
        mode_note = ", CPU Vina mode" if cpu_fallback else ""
        msg = (
            f"Docking {len(items)} compound(s) into {receptor_ref} in "
            f"{total_chunks} chunk(s) of up to {chunk_size} (box {box:g} A, "
            f"scoring {params['scoring']}{mode_note})."
        )
        return SubmittedJob(
            upstream_id=manifest_ref,
            message=msg,
            progress=progress,
            result=initial_checkpoint,
        )

    async def _run_manifest_chunk(
        self,
        chunk: dict[str, Any],
        receptor: str,
        manifest: dict[str, Any],
        storage: Any,
    ) -> dict[str, Any]:
        """Dispatch one 64-ligand chunk to POST /dock-library and store its shard."""
        from api.storage.records import retrieve_molecule

        chunk_idx = int(chunk["index"])
        items = list(chunk["items"])
        total_chunks = len(manifest["chunks"])
        params = manifest["params"]
        center = manifest["center"]
        box = float(manifest["box_size"])

        ligands_payload: list[dict[str, Any]] = []
        smiles_by_name: dict[str, Optional[str]] = {}
        chunk_errors: list[dict[str, str]] = []

        for item in items:
            name = item["name"]
            if "smiles" in item:
                smi = item["smiles"]
                smiles_by_name[name] = smi
                ligands_payload.append({"name": name, "smiles": smi})
            else:
                try:
                    raw = await retrieve_molecule(storage, item["sdf_ref"])
                    sdf_text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                except Exception as exc:  # noqa: BLE001
                    chunk_errors.append({
                        "compound": name,
                        "stage": "retrieve",
                        "error": str(exc),
                    })
                    continue
                smiles_by_name[name] = None
                ligands_payload.append({"name": name, "sdf": sdf_text})

        chunk_results: list[dict[str, Any]] = []
        engine = "unknown"
        gpu = False
        service_ms = 0

        if ligands_payload:
            payload: dict[str, Any] = {
                "receptor_pdb": receptor,
                "ligands": ligands_payload,
                "center_x": float(center[0]),
                "center_y": float(center[1]),
                "center_z": float(center[2]),
                "size_x": box,
                "size_y": box,
                "size_z": box,
                "exhaustiveness": params["exhaustiveness"],
                "num_modes": params["num_modes"],
                "remove_water": params["remove_water"],
                "remove_heteroatoms": params["remove_heteroatoms"],
                "ph": params["ph"],
                "ionize": params["ionize"],
                "enumerate_states": params["enumerate_states"],
                "max_states": params["max_states"],
                "seed": params["seed"],
                "scoring": params["scoring"],
                "hydrate": params["hydrate"],
                "timeout_s": _vina_subprocess_timeout_s(),
            }
            if params.get("flex_residues"):
                payload["flex_residues"] = params["flex_residues"]
            if params.get("search_mode"):
                payload["search_mode"] = params["search_mode"]

            response = await self._call_service(
                endpoint="/dock-library",
                method="POST",
                json_data=payload,
                timeout=DOCK_TIMEOUT,
            )
            if not response.get("success"):
                raise RuntimeError(
                    response.get("error") or f"chunk {chunk_idx + 1} returned success=false"
                )
            engine = str(response.get("engine") or "unknown")
            gpu = bool(response.get("gpu_accelerated"))
            service_ms = int(response.get("execution_time_ms") or 0)
            parsed_results, parsed_errors = _parse_dock_response(response, smiles_by_name)
            chunk_results.extend(parsed_results)
            chunk_errors.extend(parsed_errors)

        shard_ref = await storage.store(
            data_type="json",
            content=json.dumps({
                "chunk_index": chunk_idx,
                "results": chunk_results,
                "errors": chunk_errors,
            }).encode("utf-8"),
            metadata={
                "source": "dock_library_shard",
                "ephemeral": True,
                "chunk_index": chunk_idx,
            },
            description=f"DockLib chunk {chunk_idx + 1}/{total_chunks}",
        )
        best_row = (
            min(chunk_results, key=lambda r: float(r["affinity_kcal_mol"]))
            if chunk_results
            else None
        )
        best_aff = float(best_row["affinity_kcal_mol"]) if best_row else None
        best_compound = str(best_row["compound"]) if best_row else None
        sampled = sample_chunk_poses(chunk_results, chunk_idx)
        return {
            "index": chunk_idx,
            "shard_ref": shard_ref,
            "compounds_in_chunk": len(items),
            "docked": len(chunk_results),
            "failed": len(chunk_errors),
            "best_affinity": best_aff,
            "best_compound": best_compound,
            "preview_compounds": [item["compound"] for item in sampled],
            "preview_count": len(sampled),
            "engine": engine,
            "gpu": gpu,
            "service_ms": service_ms,
        }

    async def step(self, job: dict[str, Any], storage: Any) -> JobStep:
        """Dispatch up to STEP_CONCURRENCY (2) chunks concurrently and checkpoint."""
        checkpoint = dict(job.get("result") or {})
        manifest_ref = checkpoint.get("manifest_ref") or job.get("upstream_job_id")
        if not manifest_ref:
            return JobStep(done=False, error="Missing DockLib manifest reference.")

        raw_manifest = await storage.retrieve(manifest_ref)
        manifest = json.loads(raw_manifest.decode("utf-8"))
        chunks: list[dict[str, Any]] = manifest["chunks"]
        total_chunks = len(chunks)
        total_compounds = int(manifest["total_compounds"])
        receptor_ref = manifest["receptor_ref"]
        center = [float(v) for v in manifest["center"]]
        box_size = float(manifest["box_size"])
        box_warnings = list(manifest.get("box_warnings") or [])

        completed_chunks: dict[str, dict[str, Any]] = dict(
            checkpoint.get("completed_chunks") or {}
        )
        pending = [c for c in chunks if str(c["index"]) not in completed_chunks]
        if not pending:
            progress = self._build_step_progress(
                completed_chunks,
                total_chunks,
                total_compounds,
                receptor_ref,
                center=center,
                box_size=box_size,
            )
            return JobStep(
                done=True,
                progress=progress,
                checkpoint=checkpoint,
                warnings=box_warnings,
            )

        receptor = (await storage.retrieve(receptor_ref)).decode("utf-8")
        params = manifest.get("params") or {}
        cpu_fallback = bool(manifest.get("cpu_fallback")) or _requires_cpu_vina(params)
        step_concurrency = _step_concurrency_for_params(params)
        batch = pending[:step_concurrency]
        outcomes = await asyncio.gather(
            *(self._run_manifest_chunk(chunk, receptor, manifest, storage) for chunk in batch),
            return_exceptions=True,
        )

        next_preview_seq = int(checkpoint.get("preview_next_seq") or 0)
        errors: list[str] = []
        for chunk, outcome in zip(batch, outcomes):
            if isinstance(outcome, Exception):
                formatted = _format_chunk_error(
                    outcome, timeout_s=DOCK_TIMEOUT, cpu_fallback=cpu_fallback
                )
                errors.append(
                    f"chunk {int(chunk['index']) + 1}/{total_chunks}: {formatted}"
                )
            else:
                preview_compounds = list(outcome.get("preview_compounds") or [])
                if next_preview_seq >= MAX_PREVIEW_FRAMES:
                    outcome["preview_compounds"] = []
                    outcome["preview_count"] = 0
                    outcome["preview_start"] = next_preview_seq
                else:
                    allowed = min(len(preview_compounds), MAX_PREVIEW_FRAMES - next_preview_seq)
                    outcome["preview_compounds"] = preview_compounds[:allowed]
                    outcome["preview_count"] = allowed
                    outcome["preview_start"] = next_preview_seq
                    next_preview_seq += allowed
                completed_chunks[str(outcome["index"])] = outcome

        updated_checkpoint = {
            **checkpoint,
            "manifest_ref": manifest_ref,
            "completed_chunks": completed_chunks,
            "chunk_count": total_chunks,
            "chunks_stored": len(completed_chunks),
            "receptor_ref": receptor_ref,
            "center": center,
            "box_size": box_size,
            "preview_next_seq": next_preview_seq,
        }
        progress = self._build_step_progress(
            completed_chunks,
            total_chunks,
            total_compounds,
            receptor_ref,
            center=center,
            box_size=box_size,
        )
        if errors:
            return JobStep(
                done=False,
                progress=progress,
                checkpoint=updated_checkpoint,
                warnings=box_warnings,
                error=f"Docking failed on {'; '.join(errors)}",
            )

        return JobStep(
            done=len(completed_chunks) >= total_chunks,
            progress=progress,
            checkpoint=updated_checkpoint,
            warnings=box_warnings,
        )

    @staticmethod
    def _build_step_progress(
        completed_chunks: dict[str, dict[str, Any]],
        total_chunks: int,
        total_compounds: int,
        receptor_ref: str,
        *,
        center: Optional[list[float]] = None,
        box_size: Optional[float] = None,
    ) -> dict[str, Any]:
        chunks_done = len(completed_chunks)
        compounds_done = sum(
            int(c.get("compounds_in_chunk") or 0) for c in completed_chunks.values()
        )
        docked = sum(int(c.get("docked") or 0) for c in completed_chunks.values())
        failed = sum(int(c.get("failed") or 0) for c in completed_chunks.values())
        preview_count = sum(
            int(c.get("preview_count") or 0) for c in completed_chunks.values()
        )
        best_chunks = [
            (float(c["best_affinity"]), c.get("best_compound"))
            for c in completed_chunks.values()
            if c.get("best_affinity") is not None
        ]
        progress: dict[str, Any] = {
            "phase": f"chunk {chunks_done}/{total_chunks}",
            "fraction": (
                round(CHUNK_PROGRESS_MAX_FRACTION * chunks_done / total_chunks, 4)
                if total_chunks
                else CHUNK_PROGRESS_MAX_FRACTION
            ),
            "chunks_done": chunks_done,
            "total_chunks": total_chunks,
            "chunk_count": total_chunks,
            "compounds_done": compounds_done,
            "total_compounds": total_compounds,
            "docked": docked,
            "failed": failed,
            "receptor_ref": receptor_ref,
            "preview_count": preview_count,
        }
        if center is not None:
            progress["center"] = [float(v) for v in center]
        if box_size is not None:
            progress["box_size"] = float(box_size)
        if best_chunks:
            best_aff, best_cmp = min(best_chunks, key=lambda pair: pair[0])
            progress["best_affinity_kcal_mol"] = round(best_aff, 2)
            if best_cmp:
                progress["best_compound"] = str(best_cmp)
        return progress

    async def collect(
        self, job: dict[str, Any], storage: Any, poll: JobPoll
    ) -> dict[str, Any]:
        """Merge chunk shards, run batched PoseBusters, store final artifacts, clean up shards."""
        checkpoint = dict(job.get("result") or {})
        manifest_ref = checkpoint.get("manifest_ref") or job.get("upstream_job_id")
        if not manifest_ref:
            raise RuntimeError("Missing DockLib manifest reference at collect time.")

        manifest = json.loads((await storage.retrieve(manifest_ref)).decode("utf-8"))
        receptor_ref = manifest["receptor_ref"]
        receptor = (await storage.retrieve(receptor_ref)).decode("utf-8")
        center = manifest["center"]
        site = (float(center[0]), float(center[1]), float(center[2]))
        box = float(manifest["box_size"])
        occupancy = manifest.get("occupancy") or {"atoms": 0, "inside": 0, "nearest_a": 0.0}
        params = manifest["params"]
        total_compounds = int(manifest["total_compounds"])

        completed_chunks: dict[str, dict[str, Any]] = dict(
            checkpoint.get("completed_chunks") or {}
        )
        results: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        engines: set[str] = set()
        gpu = False
        service_ms = 0
        shard_refs: list[str] = []

        for key in sorted(completed_chunks, key=lambda k: int(k)):
            meta = completed_chunks[key]
            shard_ref = meta.get("shard_ref")
            if shard_ref:
                shard_refs.append(shard_ref)
                shard = json.loads((await storage.retrieve(shard_ref)).decode("utf-8"))
                results.extend(shard.get("results") or [])
                failures.extend(shard.get("errors") or [])
            if meta.get("engine"):
                engines.add(str(meta["engine"]))
            gpu = gpu or bool(meta.get("gpu"))
            service_ms += int(meta.get("service_ms") or 0)

        for warning in manifest.get("box_warnings") or []:
            failures.append({
                "compound": "(box)",
                "stage": "box",
                "error": warning.get("message") or "",
            })

        if not results:
            await self._cleanup_ephemeral(storage, shard_refs, manifest_ref)
            raise RuntimeError(
                f"Every one of the {total_compounds} compound(s) failed to dock. "
                + "; ".join(f"{f['compound']}: {f['error']}" for f in failures[:3])
            )

        if all(abs(row["affinity_kcal_mol"]) < 1e-9 for row in results):
            await self._cleanup_ephemeral(storage, shard_refs, manifest_ref)
            raise RuntimeError(
                f"All {len(results)} compound(s) scored exactly 0.00 kcal/mol, "
                "which is what docking reports when the box contains no receptor "
                f"to score against rather than a run of weak binders. The "
                f"{box:g} A box centred on ({site[0]:.2f}, {site[1]:.2f}, "
                f"{site[2]:.2f}) holds {occupancy['inside']} atom(s) of "
                f"{receptor_ref}, whose nearest atom is {occupancy['nearest_a']} A "
                "away. Re-derive the centre from this receptor's own coordinates "
                "and dock again."
            )

        results.sort(key=lambda row: row["affinity_kcal_mol"])
        pb_validation = await _validate_poses_batched(receptor, results)
        stored = await self._store(
            results, receptor_ref, job.get("arguments") or {}, storage=storage
        )
        await self._cleanup_ephemeral(storage, shard_refs, manifest_ref)

        poses_ref = stored["poses_ref"]
        top_hits = self._build_top_hits(results, poses_ref)
        artifact_refs = [
            ref
            for ref in (stored["poses_ref"], stored["scores_ref"], stored["pdbqt_ref"])
            if ref
        ]
        report: dict[str, Any] = {
            "receptor_ref": receptor_ref,
            "poses_ref": stored["poses_ref"],
            "scores_ref": stored["scores_ref"],
            "pdbqt_ref": stored["pdbqt_ref"],
            "artifact_refs": artifact_refs,
            "docked": len(results),
            "n_compounds": len(results),
            "requested": total_compounds,
            "failed": len(failures),
            "failures": failures[:20],
            "top_affinity_kcal_mol": results[0]["affinity_kcal_mol"],
            "top_hits": top_hits,
            "box_size": box,
            "exhaustiveness": params["exhaustiveness"],
            "num_modes": params["num_modes"],
            "remove_water": params["remove_water"],
            "scoring": params["scoring"],
            "engines": sorted(engines) or ["unknown"],
            "gpu_accelerated": gpu,
            "service_ms": service_ms,
            "center": [float(v) for v in center],
            "affinities": {
                row["compound"]: row["affinity_kcal_mol"] for row in results
            },
        }
        if pb_validation:
            report["pose_validation"] = {
                "total": pb_validation["total"],
                "passed": pb_validation["passed"],
                "failed": pb_validation["failed"],
                "total_docked": pb_validation.get("total_docked", len(results)),
                "mode": pb_validation.get("mode", "fast"),
                "scope": pb_validation.get("scope", "all"),
                "truncated": bool(pb_validation.get("truncated", False)),
            }
        return report

    @staticmethod
    async def _cleanup_ephemeral(
        storage: Any, shard_refs: list[str], manifest_ref: Optional[str]
    ) -> None:
        delete_fn = getattr(storage, "delete", None)
        if delete_fn is None:
            return
        for ref in [*shard_refs, *([manifest_ref] if manifest_ref else [])]:
            try:
                await delete_fn(ref)
            except Exception:
                logger.debug("Ignoring cleanup failure for temporary ref %s", ref)

    @staticmethod
    def _build_top_hits(
        results: list[dict[str, Any]], poses_ref: Optional[str], limit: int = 50
    ) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        for row in results[:limit]:
            records = row.get("refs") or []
            pose_ref = (
                f"{poses_ref}{RECORD_SEPARATOR}{records[0]}"
                if records and poses_ref
                else None
            )
            entry: dict[str, Any] = {
                "compound": row["compound"],
                "affinity_kcal_mol": row["affinity_kcal_mol"],
            }
            if row.get("smiles"):
                entry["smiles"] = row["smiles"]
            if pose_ref:
                entry["pose_ref"] = pose_ref
            vrow = row.get("pose_validation")
            if isinstance(vrow, dict) and "passes_all" in vrow:
                entry["posebusters_passed"] = bool(vrow["passes_all"])
            hits.append(entry)
        return hits

    @staticmethod
    async def _load_completed_pose_meta(
        result: dict[str, Any], storage: Any
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Load global-ranked top-1 pose metadata from a completed job's scores CSV."""
        scores_ref = result.get("scores_ref")
        ranked_entries: list[dict[str, Any]] = []
        by_compound: dict[str, dict[str, Any]] = {}

        if scores_ref:
            try:
                raw_csv = (await storage.retrieve(scores_ref)).decode("utf-8")
            except (ArtifactNotFoundError, InvalidReferenceError):
                raw_csv = ""
            if raw_csv:
                reader = csv.DictReader(io.StringIO(raw_csv))
                for row in reader:
                    compound = (row.get("compound") or "").strip()
                    if not compound or compound in by_compound:
                        continue
                    try:
                        pose_rank = int(row.get("rank") or 1)
                    except (TypeError, ValueError):
                        pose_rank = 1
                    if pose_rank != 1:
                        continue
                    pose_ref = (row.get("pose_ref") or "").strip() or None
                    record_idx: Optional[int] = None
                    if pose_ref and RECORD_SEPARATOR in pose_ref:
                        try:
                            record_idx = int(pose_ref.rsplit(RECORD_SEPARATOR, 1)[1])
                        except ValueError:
                            record_idx = None
                    try:
                        affinity = float(row.get("affinity_kcal_mol"))  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        affinity = None
                    pb_raw = (row.get("posebusters_passed") or "").strip().lower()
                    pb_passed: Optional[bool] = (
                        True if pb_raw == "true" else False if pb_raw == "false" else None
                    )
                    pb_failed_raw = (row.get("posebusters_failed_checks") or "").strip()
                    pb_failed = [s for s in pb_failed_raw.split(";") if s] if pb_failed_raw else []
                    global_rank = len(ranked_entries) + 1
                    entry: dict[str, Any] = {
                        "compound": compound,
                        "rank": global_rank,
                        "pose_ref": pose_ref,
                        "record": record_idx,
                        "affinity_kcal_mol": round(affinity, 3) if affinity is not None else None,
                        "smiles": (row.get("smiles") or "").strip() or None,
                        "posebusters_passed": pb_passed,
                        "posebusters_failed_checks": pb_failed,
                    }
                    ranked_entries.append(entry)
                    by_compound[compound] = entry

        if not ranked_entries:
            for idx, hit in enumerate(result.get("top_hits") or [], start=1):
                compound = str(hit.get("compound") or "").strip()
                if not compound or compound in by_compound:
                    continue
                pose_ref = hit.get("pose_ref")
                record_idx = None
                if pose_ref and RECORD_SEPARATOR in str(pose_ref):
                    try:
                        record_idx = int(str(pose_ref).rsplit(RECORD_SEPARATOR, 1)[1])
                    except ValueError:
                        record_idx = None
                entry = {
                    "compound": compound,
                    "rank": idx,
                    "pose_ref": pose_ref,
                    "record": record_idx,
                    "affinity_kcal_mol": hit.get("affinity_kcal_mol"),
                    "smiles": hit.get("smiles"),
                    "posebusters_passed": hit.get("posebusters_passed"),
                    "posebusters_failed_checks": [],
                }
                ranked_entries.append(entry)
                by_compound[compound] = entry

        return ranked_entries, by_compound

    @classmethod
    async def get_dock_preview(
        cls,
        job: dict[str, Any],
        storage: Any,
        *,
        after: int = -1,
        include_receptor: bool = False,
        mode: str = "live",
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return receptor context and incremental or ranked docked poses for live Mol* preview."""
        status = str(job.get("status") or "")
        progress = dict(job.get("progress") or {})
        result = dict(job.get("result") or {})

        receptor_ref = result.get("receptor_ref") or progress.get("receptor_ref")
        center = result.get("center") or progress.get("center")
        box_size = result.get("box_size") or progress.get("box_size")

        # Fallback to manifest if center/box_size were not checkpointed yet (legacy jobs).
        if (center is None or box_size is None or not receptor_ref) and (
            result.get("manifest_ref") or job.get("upstream_job_id")
        ):
            manifest_ref = result.get("manifest_ref") or job.get("upstream_job_id")
            if manifest_ref:
                try:
                    manifest = json.loads((await storage.retrieve(manifest_ref)).decode("utf-8"))
                    receptor_ref = receptor_ref or manifest.get("receptor_ref")
                    center = center if center is not None else manifest.get("center")
                    box_size = box_size if box_size is not None else manifest.get("box_size")
                except (ArtifactNotFoundError, InvalidReferenceError, ValueError):
                    pass

        receptor_pdb: Optional[str] = None
        if include_receptor and receptor_ref:
            raw_rec = await storage.retrieve(receptor_ref)
            receptor_pdb = raw_rec.decode("utf-8") if isinstance(raw_rec, bytes) else str(raw_rec)

        capped_limit = max(1, min(int(limit), MAX_PREVIEW_FRAMES))
        frames: list[dict[str, Any]] = []
        pose_meta_by_compound: dict[str, dict[str, Any]] = {}
        cursor = int(after)
        total_available = 0

        if status == "completed":
            ranked_entries, by_compound = await cls._load_completed_pose_meta(result, storage)
            pose_meta_by_compound = {
                cmp_name: {
                    "pose_ref": meta.get("pose_ref"),
                    "rank": meta.get("rank"),
                    "affinity_kcal_mol": meta.get("affinity_kcal_mol"),
                    "smiles": meta.get("smiles"),
                    "posebusters_passed": meta.get("posebusters_passed"),
                    "posebusters_failed_checks": meta.get("posebusters_failed_checks") or [],
                }
                for cmp_name, meta in by_compound.items()
            }
            total_available = len(ranked_entries)
            if mode == "ranked" and result.get("poses_ref"):
                try:
                    poses_raw = (await storage.retrieve(result["poses_ref"])).decode("utf-8")
                    blocks = split_sdf_records(poses_raw)
                except (ArtifactNotFoundError, InvalidReferenceError):
                    blocks = []
                start_idx = max(0, int(after) + 1)
                for seq_idx, entry in enumerate(ranked_entries[start_idx : start_idx + capped_limit], start=start_idx):
                    rec = entry.get("record")
                    if rec is None or rec < 1 or rec > len(blocks):
                        continue
                    frames.append({
                        "seq": seq_idx,
                        "compound": entry["compound"],
                        "smiles": entry.get("smiles"),
                        "affinity_kcal_mol": entry.get("affinity_kcal_mol"),
                        "rank": entry.get("rank"),
                        "pose_ref": entry.get("pose_ref"),
                        "posebusters_passed": entry.get("posebusters_passed"),
                        "posebusters_failed_checks": entry.get("posebusters_failed_checks") or [],
                        "is_chunk_best": seq_idx == 0,
                        "sdf": stamp_sdf_title(blocks[rec - 1], entry["compound"]),
                    })
                    cursor = seq_idx
        else:
            completed_chunks: dict[str, dict[str, Any]] = dict(
                result.get("completed_chunks") or {}
            )
            ordered_chunks = sorted(
                completed_chunks.values(),
                key=lambda c: (
                    int(c.get("preview_start", 10**9)),
                    int(c.get("index", 0)),
                ),
            )
            running_seq = 0
            for meta in ordered_chunks:
                chunk_idx = int(meta.get("index", 0))
                preview_compounds = list(meta.get("preview_compounds") or [])
                p_start = int(meta.get("preview_start", running_seq))
                p_count = int(meta.get("preview_count", len(preview_compounds)))
                running_seq = max(running_seq, p_start + p_count)
                total_available = max(total_available, p_start + p_count)

                # Legacy checkpoints without preview_compounds still fall back to sampling.
                if p_count > 0 and (p_start + p_count - 1) <= int(after):
                    continue
                if len(frames) >= capped_limit:
                    continue

                shard_ref = meta.get("shard_ref")
                if not shard_ref:
                    continue
                try:
                    shard = json.loads((await storage.retrieve(shard_ref)).decode("utf-8"))
                except (ArtifactNotFoundError, InvalidReferenceError, ValueError):
                    # Shard may have just been cleaned up during collect().
                    continue

                shard_results = list(shard.get("results") or [])
                if preview_compounds:
                    by_name = {
                        str(r["compound"]): r
                        for r in shard_results
                        if r.get("poses") and r["poses"][0].get("sdf")
                    }
                    best_name = meta.get("best_compound")
                    for offset, cmp_name in enumerate(preview_compounds):
                        seq = p_start + offset
                        if seq <= int(after) or len(frames) >= capped_limit:
                            continue
                        row = by_name.get(str(cmp_name))
                        if row is None:
                            continue
                        top_pose = row["poses"][0]
                        frame: dict[str, Any] = {
                            "seq": seq,
                            "compound": str(row["compound"]),
                            "smiles": row.get("smiles"),
                            "affinity_kcal_mol": round(float(row["affinity_kcal_mol"]), 3),
                            "chunk_index": chunk_idx,
                            "is_chunk_best": (
                                str(row["compound"]) == str(best_name)
                                if best_name
                                else offset == 0
                            ),
                            "sdf": stamp_sdf_title(str(top_pose["sdf"]), str(row["compound"])),
                        }
                        if top_pose.get("rotatable_bonds") is not None:
                            frame["rotatable_bonds"] = int(top_pose["rotatable_bonds"])
                        frames.append(frame)
                        cursor = max(cursor, seq)
                else:
                    sampled = sample_chunk_poses(shard_results, chunk_idx)
                    total_available = max(total_available, p_start + len(sampled))
                    for offset, item in enumerate(sampled):
                        seq = p_start + offset
                        if seq <= int(after) or len(frames) >= capped_limit:
                            continue
                        frames.append({"seq": seq, **item})
                        cursor = max(cursor, seq)

        payload: dict[str, Any] = {
            "job_id": job["id"],
            "status": status,
            "mode": mode,
            "progress": progress,
            "receptor_ref": receptor_ref,
            "center": center,
            "box_size": box_size,
            "frames": frames,
            "cursor": cursor,
            "total_available": total_available,
            "poses_ref": result.get("poses_ref"),
            "scores_ref": result.get("scores_ref"),
            "pose_meta_by_compound": pose_meta_by_compound,
        }
        if include_receptor and receptor_pdb is not None:
            payload["receptor_pdb"] = receptor_pdb
        return payload

    @classmethod
    async def save_dock_pose(
        cls,
        job: dict[str, Any],
        storage: Any,
        *,
        compound: str,
        chunk_index: Optional[int] = None,
    ) -> dict[str, Any]:
        """Persist one docked pose from a running shard or completed SDF as a permanent artifact."""
        target = (compound or "").strip()
        if not target:
            raise ValueError("compound is required")

        result = dict(job.get("result") or {})
        progress = dict(job.get("progress") or {})
        receptor_ref = result.get("receptor_ref") or progress.get("receptor_ref")

        sdf_text: Optional[str] = None
        affinity: Optional[float] = None
        smiles: Optional[str] = None
        pose_ref: Optional[str] = None
        pb_passed: Optional[bool] = None
        found_chunk: Optional[int] = chunk_index

        # 1. Completed job path: read from permanent poses_ref + scores_ref.
        if result.get("poses_ref"):
            _, by_compound = await cls._load_completed_pose_meta(result, storage)
            meta = by_compound.get(target)
            if meta is not None and meta.get("record"):
                poses_raw = (await storage.retrieve(result["poses_ref"])).decode("utf-8")
                blocks = split_sdf_records(poses_raw)
                rec = int(meta["record"])
                if 1 <= rec <= len(blocks):
                    sdf_text = blocks[rec - 1]
                    affinity = meta.get("affinity_kcal_mol")
                    smiles = meta.get("smiles")
                    pose_ref = meta.get("pose_ref")
                    pb_passed = meta.get("posebusters_passed")

        # 2. Running job path: read from the matching chunk shard (or scan shards).
        if sdf_text is None:
            completed_chunks: dict[str, dict[str, Any]] = dict(
                result.get("completed_chunks") or {}
            )
            candidate_keys: list[str] = []
            if chunk_index is not None and str(chunk_index) in completed_chunks:
                candidate_keys.append(str(chunk_index))
            for k in sorted(completed_chunks, key=lambda key: int(key)):
                if k not in candidate_keys:
                    candidate_keys.append(k)

            for key in candidate_keys:
                shard_ref = completed_chunks[key].get("shard_ref")
                if not shard_ref:
                    continue
                try:
                    shard = json.loads((await storage.retrieve(shard_ref)).decode("utf-8"))
                except (ArtifactNotFoundError, InvalidReferenceError, ValueError):
                    continue
                for row in shard.get("results") or []:
                    if str(row.get("compound") or "").strip() != target:
                        continue
                    poses = row.get("poses") or []
                    if poses and poses[0].get("sdf"):
                        sdf_text = str(poses[0]["sdf"])
                        affinity = round(float(row["affinity_kcal_mol"]), 3)
                        smiles = row.get("smiles")
                        found_chunk = int(key)
                        break
                if sdf_text is not None:
                    break

        if sdf_text is None:
            raise ArtifactNotFoundError(
                f"Pose for compound '{target}' not found in DockLib job {job['id']}"
            )

        stamped = stamp_sdf_title(sdf_text, target)
        aff_label = f" ({affinity:.2f} kcal/mol)" if affinity is not None else ""
        rec_label = f" in {receptor_ref}" if receptor_ref else ""
        metadata: dict[str, Any] = {
            "source": "dock_library_preview",
            "job_id": job["id"],
            "compound": target,
            "receptor_ref": receptor_ref,
        }
        if smiles:
            metadata["smiles"] = smiles
        if affinity is not None:
            metadata["affinity_kcal_mol"] = affinity
        if pose_ref:
            metadata["pose_ref"] = pose_ref
        if found_chunk is not None:
            metadata["chunk_index"] = found_chunk
        if pb_passed is not None:
            metadata["posebusters_passed"] = pb_passed

        saved_ref = await storage.store(
            data_type="sdf",
            content=stamped.encode("utf-8"),
            metadata=metadata,
            description=f"Docked pose of {target}{aff_label}{rec_label}",
        )
        return {
            "reference": saved_ref,
            "compound": target,
            "affinity_kcal_mol": affinity,
            "smiles": smiles,
            "receptor_ref": receptor_ref,
            "pose_ref": pose_ref,
        }

    async def _gather_ligands(
        self, arguments: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Resolve the request's compounds to (name, sdf) pairs (sync fallback)."""
        from api.storage.records import retrieve_molecule

        smiles = list(arguments.get("smiles") or [])
        refs = list(arguments.get("ligand_sdf_refs") or [])
        names = list(arguments.get("names") or [])
        if arguments.get("library_ref"):
            names, smiles = await self._library(arguments)
        count = len(smiles) or len(refs)
        default_names = [f"cmp{i + 1:04d}" for i in range(count)]
        names = (names + default_names)[:count] if names else default_names
        _check_unique_names(
            names,
            names_column=arguments.get("names_column")
            if arguments.get("library_ref")
            else None,
        )

        ligands: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []

        if smiles:
            async def one(index: int, text: str) -> None:
                try:
                    sdf = await self._embed_cached(text)
                except Exception as exc:  # noqa: BLE001
                    failures.append({
                        "compound": names[index],
                        "stage": "embed",
                        "error": str(exc),
                    })
                    return
                ligands.append({
                    "compound": names[index], "sdf": sdf, "smiles": text,
                })

            await asyncio.gather(*(one(i, s) for i, s in enumerate(smiles)))
        else:
            for index, ref in enumerate(refs):
                try:
                    sdf = await retrieve_molecule(self._storage, ref)
                    text = sdf.decode("utf-8") if isinstance(sdf, bytes) else str(sdf)
                except (InvalidReferenceError, ArtifactNotFoundError) as exc:
                    failures.append({
                        "compound": names[index], "stage": "retrieve", "error": str(exc),
                    })
                    continue
                except Exception as exc:  # noqa: BLE001
                    failures.append({
                        "compound": names[index], "stage": "retrieve", "error": str(exc),
                    })
                    continue
                ligands.append({"compound": names[index], "sdf": text, "ref": ref})

        ligands.sort(key=lambda entry: entry["compound"])
        return ligands, failures

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Synchronous fallback when no JobManager is bound (evals & unit tests)."""
        try:
            receptor_ref, receptor, center, _items = await self._validate_inputs(arguments)
        except LibraryError as exc:
            return ToolResult.invalid_arguments(str(exc))
        except RuntimeError as exc:
            return ToolResult.error(str(exc))

        try:
            ligands, failures = await self._gather_ligands(arguments)
        except LibraryError as exc:
            return ToolResult.invalid_arguments(str(exc))
        if not ligands:
            return ToolResult.error(
                "No compound could be prepared for docking. "
                + "; ".join(f"{f['compound']}: {f['error']}" for f in failures[:3])
            )
        count = len(ligands) + len(failures)

        spans = [sdf_span(entry["sdf"]) for entry in ligands]
        span = round(max(spans), 1) if spans else 0.0
        box = float(arguments.get("box_size") or box_for_spans(spans))

        site = (center[0], center[1], center[2])
        occupancy = box_occupancy(pdb_heavy_atoms(receptor), site, box)
        if occupancy["atoms"] and not occupancy["inside"]:
            return ToolResult.invalid_arguments(
                empty_box_message(receptor_ref, site, box, occupancy)
            )
        if occupancy["atoms"] and occupancy["inside"] < MIN_BOX_ATOMS:
            failures.append({
                "compound": "(box)", "stage": "box",
                "error": (
                    f"only {occupancy['inside']} receptor atom(s) lie inside the "
                    f"{box:g} A box, so most of it is solvent; the scores below "
                    "describe a shallow site at best."
                ),
            })

        params = _extract_dock_params(arguments)
        smiles_by_name = {e["compound"]: e.get("smiles") for e in ligands}
        engines: set[str] = set()
        gpu = False
        total_service_ms = 0
        results: list[dict[str, Any]] = []

        # Chunk large synchronous runs too so there is no 150-ligand cap here either.
        cpu_fallback = _requires_cpu_vina(params)
        chunk_size = _chunk_size_for_params(params)
        batches = [
            ligands[start : start + chunk_size]
            for start in range(0, len(ligands), chunk_size)
        ]
        for batch in batches:
            payload: dict[str, Any] = {
                "receptor_pdb": receptor,
                "ligands": [
                    {"name": e["compound"], "sdf": e["sdf"]} for e in batch
                ],
                "center_x": center[0],
                "center_y": center[1],
                "center_z": center[2],
                "size_x": box, "size_y": box, "size_z": box,
                "exhaustiveness": params["exhaustiveness"],
                "num_modes": params["num_modes"],
                "remove_water": params["remove_water"],
                "remove_heteroatoms": params["remove_heteroatoms"],
                "ph": params["ph"],
                "ionize": params["ionize"],
                "enumerate_states": params["enumerate_states"],
                "max_states": params["max_states"],
                "seed": params["seed"],
                "scoring": params["scoring"],
                "hydrate": params["hydrate"],
                "timeout_s": _vina_subprocess_timeout_s(),
            }
            if params.get("flex_residues"):
                payload["flex_residues"] = params["flex_residues"]
            if params.get("search_mode"):
                payload["search_mode"] = params["search_mode"]
            try:
                response = await self._call_service(
                    endpoint="/dock-library",
                    method="POST",
                    json_data=payload,
                    timeout=DOCK_TIMEOUT,
                )
            except Exception as exc:  # noqa: BLE001
                formatted = _format_chunk_error(
                    exc, timeout_s=DOCK_TIMEOUT, cpu_fallback=cpu_fallback
                )
                return ToolResult.error(f"The library could not be docked: {formatted}")

            if not response.get("success"):
                return ToolResult.error(
                    f"Docking failed: {response.get('error') or 'no reason given'}"
                )

            engines.add(response.get("engine", "unknown"))
            gpu = gpu or bool(response.get("gpu_accelerated"))
            total_service_ms += int(response.get("execution_time_ms") or 0)
            batch_results, batch_failures = _parse_dock_response(response, smiles_by_name)
            results.extend(batch_results)
            failures.extend(batch_failures)

        if not results:
            return ToolResult.error(
                f"Every one of the {len(ligands)} compound(s) failed to dock. "
                + "; ".join(f"{f['compound']}: {f['error']}" for f in failures[:3])
            )

        if all(abs(row["affinity_kcal_mol"]) < 1e-9 for row in results):
            return ToolResult.error(
                f"All {len(results)} compound(s) scored exactly 0.00 kcal/mol, "
                "which is what docking reports when the box contains no receptor "
                f"to score against rather than a run of weak binders. The "
                f"{box:g} A box centred on ({site[0]:.2f}, {site[1]:.2f}, "
                f"{site[2]:.2f}) holds {occupancy['inside']} atom(s) of "
                f"{receptor_ref}, whose nearest atom is {occupancy['nearest_a']} A "
                "away. Re-derive the centre from this receptor's own coordinates "
                "and dock again."
            )

        results.sort(key=lambda row: row["affinity_kcal_mol"])

        # Batch PoseBusters geometry/steric validation on top-1 pose per compound
        # (annotates scores CSV & warns prominently; never discards docked poses).
        from .pose_validation import format_pose_validation_note

        pb_validation = await _validate_poses_batched(receptor, results)
        stored = await self._store(results, receptor_ref, arguments)
        top_hits = self._build_top_hits(results, stored["poses_ref"])

        report = {
            "receptor_ref": receptor_ref,
            "poses_ref": stored["poses_ref"],
            "scores_ref": stored["scores_ref"],
            "docked": len(results),
            "n_compounds": len(results),
            "top_affinity_kcal_mol": results[0]["affinity_kcal_mol"],
            "top_hits": top_hits,
            "requested": count,
            "failed": len(failures),
            "failures": failures[:20],
            "box_size": box,
            "ligand_span_a": span,
            "exhaustiveness": params["exhaustiveness"],
            "num_modes": params["num_modes"],
            "remove_water": params["remove_water"],
            "engines": sorted(engines),
            "gpu_accelerated": gpu,
            "service_ms": total_service_ms,
            "center": [float(v) for v in center],
            "affinities": {
                row["compound"]: row["affinity_kcal_mol"] for row in results
            },
            **(
                {
                    "pose_validation": {
                        "total": pb_validation.get("total", 0),
                        "passed": pb_validation.get("passed", 0),
                        "failed": pb_validation.get("failed", 0),
                        "total_docked": pb_validation.get("total_docked", len(results)),
                        "mode": pb_validation.get("mode", "fast"),
                        "scope": pb_validation.get("scope", "all"),
                        "truncated": bool(pb_validation.get("truncated", False)),
                        "results": pb_validation.get("results", []),
                    }
                }
                if pb_validation
                else {}
            ),
        }
        text = describe(report, results)
        pb_note = format_pose_validation_note(pb_validation, batch=True)
        if pb_note:
            text += "\n\n" + pb_note.rstrip("\n")
        return ToolResult.text(text, metadata=report)

    async def _store(
        self,
        results: list[dict[str, Any]],
        receptor_ref: str,
        arguments: dict[str, Any],
        *,
        storage: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Keep every pose as one SDF, plus a manifest naming the compounds.

        One artifact rather than one per compound: a large library would
        otherwise put hundreds of references into the conversation, and the next
        step wants the set.
        """
        target_storage = storage if storage is not None else self._storage
        blocks: list[str] = []
        manifest: list[dict[str, Any]] = []
        for row in results:
            for pose in row["poses"]:
                if not pose.get("sdf"):
                    continue
                record = len(blocks) + 1
                blocks.append(pose["sdf"])
                manifest.append({
                    "record": record,
                    "compound": row["compound"],
                    "rank": pose["rank"],
                    "affinity_kcal_mol": pose["affinity"],
                })
                # The reference that shows this pose, recorded against the
                # compound that produced it. Without it the ranking in the
                # response names compounds the viewer cannot be pointed at.
                row.setdefault("refs", []).append(record)

        poses_ref = None
        if blocks:
            poses_ref = await target_storage.store(
                data_type="sdf",
                content=join_sdf_records(blocks).encode("utf-8"),
                metadata={
                    "source": self.name,
                    "receptor_ref": receptor_ref,
                    "records": manifest,
                    "compounds": [row["compound"] for row in results],
                },
                description=(
                    arguments.get("description")
                    or f"{len(results)} compound(s) docked into {receptor_ref}"
                ),
            )
        # The PDBQT text is what a complex is folded from, and it is bulky, so
        # it stays in an artifact rather than in the tool's response.
        pdbqt_ref = await target_storage.store(
            data_type="json",
            content=json.dumps({
                "receptor_ref": receptor_ref,
                "poses": [
                    {
                        "compound": row["compound"],
                        "rank": pose["rank"],
                        "affinity": pose["affinity"],
                        "pdbqt": pose["pdbqt"],
                    }
                    for row in results for pose in row["poses"] if pose.get("pdbqt")
                ],
            }).encode("utf-8"),
            metadata={"source": self.name, "receptor_ref": receptor_ref},
            description=f"Docked pose coordinates for {receptor_ref}",
        )

        # The ranking as a table, because the response's own is prose: it is
        # capped at 40 rows, the session log keeps only its first line, and a
        # long conversation degrades it out of context altogether. A later turn
        # asking "show me the best one" then has nowhere to look.
        scores_ref = None
        if poses_ref:
            has_pb = any(row.get("pose_validation") for row in results)
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            header = ["pose_ref", "compound", "rank", "affinity_kcal_mol", "smiles"]
            if has_pb:
                header.extend([
                    "posebusters_passed",
                    "posebusters_failed_checks",
                    "min_protein_ligand_distance_a",
                ])
            writer.writerow(header)
            for row in results:
                vrow = row.get("pose_validation") or {}
                for pose, record in zip(row["poses"], row.get("refs") or []):
                    csv_row = [
                        f"{poses_ref}{RECORD_SEPARATOR}{record}",
                        row["compound"],
                        pose["rank"],
                        f"{pose['affinity']:.2f}",
                        row.get("smiles") or "",
                    ]
                    if has_pb:
                        if pose["rank"] == 1 and vrow:
                            csv_row.extend([
                                str(bool(vrow.get("passes_all"))).lower(),
                                ";".join(vrow.get("failed_checks") or []),
                                (
                                    f"{vrow['min_protein_ligand_distance_a']:.3f}"
                                    if vrow.get("min_protein_ligand_distance_a") is not None
                                    else ""
                                ),
                            ])
                        else:
                            csv_row.extend(["", "", ""])
                    writer.writerow(csv_row)
            scores_ref = await target_storage.store(
                data_type="csv",
                content=buffer.getvalue().encode("utf-8"),
                metadata={
                    "source": self.name,
                    "receptor_ref": receptor_ref,
                    "poses_ref": poses_ref,
                },
                description=f"Docking scores and pose references for {poses_ref}",
            )
        return {
            "poses_ref": poses_ref,
            "pdbqt_ref": pdbqt_ref,
            "scores_ref": scores_ref,
        }


def describe(report: dict[str, Any], results: list[dict[str, Any]]) -> str:
    """The run, then the compounds in score order."""
    lines = [
        f"Docked {report['docked']} of {report['requested']} compound(s) into "
        f"{report['receptor_ref']}.",
        f"Box {report['box_size']:g} A (widest free conformer spans "
        f"{report['ligand_span_a']:g} A), exhaustiveness "
        f"{report['exhaustiveness']}, "
        f"{'waters kept' if not report['remove_water'] else 'waters stripped'}, "
        f"engine {', '.join(report['engines'])}.",
        "",
        f"{'compound':<14}{'affinity':>10}  poses  best pose",
    ]
    poses_ref = report.get("poses_ref") or ""
    for row in results[:40]:
        records = row.get("refs") or []
        best = f"{poses_ref}{RECORD_SEPARATOR}{records[0]}" if records and poses_ref else ""
        lines.append(
            f"{row['compound']:<14}{row['affinity_kcal_mol']:>10.2f}  "
            f"{len(row['poses']):>5}  {best}"
        )
    if len(results) > 40:
        lines.append(f"... and {len(results) - 40} more, all in the stored set.")

    if report["failed"]:
        lines.append("")
        lines.append(f"{report['failed']} compound(s) failed:")
        for failure in report["failures"][:10]:
            lines.append(
                f"  {failure['compound']}: {failure['stage']}: {failure['error'][:120]}"
            )

    if report.get("poses_ref"):
        lines.append("")
        lines.append(
            f"Poses stored as {report['poses_ref']}. Build a pharmacophore from them "
            f"with pharmacophore_model(poses_ref='{report['poses_ref']}', "
            f"receptor_ref='{report['receptor_ref']}')."
        )
        if report.get("scores_ref"):
            lines.append(
                f"Every compound's score and pose reference is in "
                f"{report['scores_ref']}: aevom.load_table('{report['scores_ref']}') "
                "returns one row per pose, so a later turn can find a compound's "
                "pose without re-deriving it. Read the poses themselves with "
                f"aevom.load_sdf_records('{report['poses_ref']}'), which pairs each "
                "record reference with its molecule."
            )
    return "\n".join(lines)
