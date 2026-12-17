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

"""FastAPI service for protein-ligand interaction profiling.

Endpoints:
- ``/health`` -- liveness
- ``/interactions`` -- profile one or more structures and fold a consensus

One request carries the whole ensemble rather than one structure, because the
question worth asking of ten diffusion samples is what they agree on, and that is
not answerable one HTTP call at a time.
"""

import asyncio
import logging
import os
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .align import POCKET_RADIUS_A, AlignmentError, align
from .consensus import (
    GRADED_ENSEMBLE,
    MAX_MINORITY_REPORTED,
    compare,
    default_threshold,
    fold,
    mismatch_budget,
)
from .formats import ConversionError, to_pdb
from .interactions import (
    CLASS_LABELS,
    FAMILIES,
    FAMILY_LABELS,
    INTERACTION_CLASSES,
    ProfilingError,
    profile,
)

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# PLIP writes the protonated structure to a fixed path when reading from a
# string, so two analyses running at once would race on that file. Hence one at a
# time. The lock is taken per structure rather than per request: a 25-structure
# ensemble would otherwise hold it for half a minute and stall every other
# session, and interleaving costs nothing since each analysis is independent.
_analysis_lock = asyncio.Lock()

# Bounds on one request. Twenty-five covers Boltz-2's ten diffusion samples and
# Vina's nine modes with room to spare.
MAX_STRUCTURES = 25
MAX_STRUCTURE_BYTES = 40 * 1024 * 1024


class HealthCheckFilter(logging.Filter):
    """Suppress health check access logs unless LOG_LEVEL is DEBUG."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/health" in message and "GET" in message:
            return LOG_LEVEL == "DEBUG"
        return True


logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("uvicorn.access").addFilter(HealthCheckFilter())

_health_initialized = False

app = FastAPI(
    title="PLIP Service",
    description="Protein-ligand interaction profiling using PLIP",
    version="1.0.0",
)


class Structure(BaseModel):
    """One structure to profile."""

    name: str = Field(..., description="Label for this structure, used in the consensus")
    content: str = Field(..., description="Structure text, PDB or mmCIF")


class InteractionsRequest(BaseModel):
    """Request model for interaction profiling."""

    structures: list[Structure] = Field(
        ...,
        min_length=1,
        max_length=MAX_STRUCTURES,
        description="Structures to profile. Several means a consensus is folded.",
    )
    ligand: str = Field(
        default="",
        description=(
            "Optional hetid ('E20') or full identifier ('E20:A:2001') to "
            "profile. Defaults to the largest interacting ligand."
        ),
    )
    consensus_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of structures an interaction must appear in. Defaults to "
            "0.5, or 0.6 for an ensemble of 8 or more."
        ),
    )
    reference_fingerprint: Optional[list[str]] = Field(
        default=None,
        description=(
            "A target fingerprint to score this ensemble against. Keys in "
            "either vocabulary; compared in the coarse one."
        ),
    )
    reference_structures: Optional[list[Structure]] = Field(
        default=None,
        max_length=MAX_STRUCTURES,
        description=(
            "Structures whose own consensus becomes the target fingerprint. "
            "Use instead of reference_fingerprint when the target is a complex "
            "rather than a list of keys."
        ),
    )
    similarity_bar: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description=(
            "A similarity the comparison has to clear. Supplying it adds the "
            "mismatch budget it implies for a target of this size."
        ),
    )


class InteractionsResponse(BaseModel):
    """Response model for interaction profiling."""

    success: bool
    structures: Optional[list[dict]] = None
    consensus: Optional[dict] = None
    consensus_residues: Optional[list[dict]] = None
    class_fingerprint: Optional[list[str]] = None
    contact_points: Optional[dict[str, list[float]]] = None
    point_spread: Optional[dict[str, float]] = None
    comparison: Optional[dict] = None
    reference: Optional[dict] = None
    overlay: Optional[dict] = None
    failed: Optional[list[dict]] = None
    families: Optional[dict] = None
    classes: Optional[dict] = None
    error: Optional[str] = None


class AlignRequest(BaseModel):
    """Request model for superposing a candidate complex on a reference one."""

    reference_pdb: str = Field(
        ..., description="The complex whose frame everything is reported in"
    )
    candidate_pdb: str = Field(..., description="The complex to move")
    reference_ligand: str = Field(
        default="",
        description=(
            "Residue name, chain, or NAME:CHAIN:NUMBER. Defaults to the "
            "largest non-artifact HETATM group."
        ),
    )
    candidate_ligand: str = Field(
        default="", description="Same, for the candidate structure"
    )
    contact_points: Optional[dict[str, list[float]]] = Field(
        default=None,
        description=(
            "Reference contact coordinates keyed as a class fingerprint is, "
            "from an /interactions call on the reference. Each one gets a "
            "distance to the candidate's nearest atom."
        ),
    )
    pocket_radius: float = Field(
        default=POCKET_RADIUS_A,
        gt=0.0,
        le=50.0,
        description="Distance from the reference ligand that counts as pocket",
    )


class AlignResponse(BaseModel):
    """Response model for a superposition."""

    success: bool
    rmsd: Optional[float] = None
    matched_residues: Optional[int] = None
    overlay_pdb: Optional[str] = None
    centroid_shift: Optional[float] = None
    reference_ligand: Optional[str] = None
    candidate_ligand: Optional[str] = None
    reference_ligand_chain: Optional[str] = None
    candidate_ligand_chain: Optional[str] = None
    displacements: Optional[list[dict]] = None
    num_reached: Optional[int] = None
    num_near: Optional[int] = None
    num_far: Optional[int] = None
    warnings: Optional[list[str]] = None
    error: Optional[str] = None


@app.get("/health")
async def health():
    """Health check endpoint."""
    global _health_initialized

    if not _health_initialized:
        logger.info("PLIP service is online and healthy")
        _health_initialized = True
    else:
        logger.debug("Health check heartbeat")

    return {"status": "healthy", "service": "plip"}


@app.get("/families")
async def families():
    """Report the interaction families this service detects."""
    return {
        "families": [
            {
                "name": name,
                "label": FAMILY_LABELS[name],
                "interaction_class": INTERACTION_CLASSES[name],
            }
            for name in FAMILIES
        ],
        "classes": CLASS_LABELS,
        "max_structures": MAX_STRUCTURES,
    }


# Elements that are a cofactor rather than part of the protein or the ligand.
# Reported by absence as much as by presence: a metalloenzyme co-folded without
# its metal has an apo site, and every interaction PLIP finds there is a
# substitute for the one that actually anchors the ligand.
_COFACTOR_ELEMENTS = frozenset(
    "ZN MG MN FE CU CA NI CO CD NA K".split()
)


def _cofactors(pdb_text: str) -> list[str]:
    """Metal ions and heme present as HETATM, by residue name."""
    found: set[str] = set()
    for line in pdb_text.splitlines():
        if not line.startswith("HETATM"):
            continue
        residue = line[17:20].strip().upper()
        element = line[76:78].strip().upper()
        if residue in ("HEM", "HEC", "HEA", "HEB", "SF4", "FES", "NAP", "FAD",
                       "FMN", "PLP", "SAM", "COA", "NAD"):
            found.add(residue)
        elif element in _COFACTOR_ELEMENTS and residue == element:
            found.add(residue)
    return sorted(found)


def _profile_one(name: str, content: str, ligand: str) -> dict:
    """Convert, profile, and package one structure. Runs in a worker thread."""
    pdb_text = to_pdb(content)
    result = profile(pdb_text, ligand=ligand)
    payload = result.to_dict()
    payload["name"] = name
    site = result.site()
    payload["fingerprint"] = site.fingerprint if site else []
    payload["class_fingerprint"] = site.class_fingerprint if site else []
    payload["contact_points"] = site.contact_points() if site else {}
    payload["cofactors"] = _cofactors(pdb_text)
    return payload


async def _profile_many(structures: list[Structure], ligand: str) -> tuple[list[dict], list[dict]]:
    """Profile an ensemble, keeping failures rather than raising on them."""
    profiled: list[dict] = []
    failed: list[dict] = []
    for structure in structures:
        try:
            async with _analysis_lock:
                payload = await asyncio.to_thread(
                    _profile_one, structure.name, structure.content, ligand
                )
        except (ConversionError, ProfilingError) as exc:
            logger.warning("Could not profile %s: %s", structure.name, exc)
            failed.append({"name": structure.name, "error": str(exc)})
            continue
        # One bad input must not fail the batch.
        except (Exception, SystemExit) as exc:
            logger.exception("Unexpected failure profiling %s", structure.name)
            failed.append({"name": structure.name, "error": str(exc)})
            continue
        profiled.append(payload)
    return profiled, failed


async def _overlay_against(
    candidate_pdb: str,
    reference_pdb: str,
    ligand: str,
    contact_points: dict[str, list[float]],
) -> Optional[dict]:
    """Superpose the first candidate pose on the reference, for the viewer.

    One pose, not the ensemble: the overlay exists to be looked at, and ten
    ligands in one pocket is not a picture anyone can read. The first is as
    good a representative as any, since the comparison it illustrates was folded
    over all of them.

    Returns None rather than raising. The comparison is the answer and the
    overlay is an illustration of it; a structure pair that will not superpose
    must not take the comparison down with it.
    """
    try:
        result = await asyncio.to_thread(
            align,
            reference_pdb=to_pdb(reference_pdb),
            candidate_pdb=to_pdb(candidate_pdb),
            reference_ligand=ligand,
            candidate_ligand=ligand,
            contact_points=contact_points,
        )
    except (AlignmentError, ConversionError) as exc:
        logger.info("No overlay for this comparison: %s", exc)
        return None
    except Exception:  # noqa: BLE001 - an illustration must not fail the answer
        logger.exception("Unexpected failure building the overlay")
        return None
    return result.to_dict()


def _to_class_keys(keys: list[str]) -> list[str]:
    """Accept a fingerprint in either vocabulary and return the coarse one.

    A caller holding keys from an earlier call has the fine vocabulary; one
    quoting a target by hand may write either. Translating here means the
    comparison is always like-for-like, rather than silently scoring a
    four-field key against a three-field one and finding nothing in common.
    """
    out: set[str] = set()
    for key in keys:
        parts = key.split(":")
        if len(parts) == 4:
            chain, number, _name, family = parts
            out.add(f"{chain}:{number}:{INTERACTION_CLASSES.get(family, family)}")
        elif len(parts) == 3:
            chain, number, family = parts
            out.add(f"{chain}:{number}:{INTERACTION_CLASSES.get(family, family)}")
    return sorted(out)


@app.post("/interactions", response_model=InteractionsResponse)
async def interactions(request: InteractionsRequest):
    """Profile protein-ligand interactions and fold a consensus across structures.

    Each structure is profiled independently; a structure that cannot be read is
    reported in ``failed`` rather than failing the whole request, so one bad
    diffusion sample does not discard the other nine.

    Args:
        request: Structures, optional ligand designation, consensus threshold.

    Returns:
        Per-structure interactions, the consensus fold, and any failures.
    """
    logger.info(
        f"Profiling {len(request.structures)} structure(s) "
        f"(ligand={request.ligand or 'auto'}, "
        f"threshold={request.consensus_threshold})"
    )

    oversized = [
        structure.name
        for structure in request.structures
        if len(structure.content.encode("utf-8")) > MAX_STRUCTURE_BYTES
    ]
    if oversized:
        return InteractionsResponse(
            success=False,
            error=(
                f"These structures exceed the "
                f"{MAX_STRUCTURE_BYTES // (1024 * 1024)}MB per-structure limit: "
                f"{', '.join(oversized)}"
            ),
        )

    profiled, failed = await _profile_many(request.structures, request.ligand)

    if not profiled:
        return InteractionsResponse(
            success=False,
            failed=failed,
            error=(
                "None of the structures could be profiled. "
                + "; ".join(entry["error"] for entry in failed[:3])
            ),
        )

    threshold = (
        request.consensus_threshold
        if request.consensus_threshold is not None
        else default_threshold(len(profiled))
    )
    consensus = fold(
        {payload["name"]: payload["fingerprint"] for payload in profiled},
        threshold=threshold,
    )
    class_consensus = fold(
        {payload["name"]: payload["class_fingerprint"] for payload in profiled},
        threshold=threshold,
        points={payload["name"]: payload["contact_points"] for payload in profiled},
    )
    class_fingerprint = [entry.key for entry in class_consensus.conserved]
    contact_points = {
        entry.key: entry.ligand_point
        for entry in class_consensus.conserved
        if entry.ligand_point is not None
    }
    # Alongside the point, how far apart the structures put it. A position
    # without a tolerance is half a pharmacophore feature, and the `reference`
    # block below has reported both since it was written -- the primary
    # consensus computed the spread and then dropped it on the floor.
    point_spread = {
        entry.key: entry.point_spread
        for entry in class_consensus.conserved
        if entry.point_spread is not None
    }

    comparison = None
    reference = None
    ref_profiled: list[dict] = []
    if request.reference_structures:
        ref_profiled, ref_failed = await _profile_many(
            request.reference_structures, request.ligand
        )
        failed.extend(ref_failed)
        if ref_profiled:
            ref_consensus = fold(
                {p["name"]: p["class_fingerprint"] for p in ref_profiled},
                threshold=default_threshold(len(ref_profiled)),
                points={p["name"]: p["contact_points"] for p in ref_profiled},
            )
            target = [entry.key for entry in ref_consensus.conserved]
            target_points = {
                entry.key: entry.ligand_point
                for entry in ref_consensus.conserved
                if entry.ligand_point is not None
            }
            reference = {
                "source": "structures",
                "structures": len(ref_profiled),
                "threshold": ref_consensus.threshold,
                "class_fingerprint": target,
                "contact_points": target_points,
                "point_spread": {
                    entry.key: entry.point_spread
                    for entry in ref_consensus.conserved
                    if entry.point_spread is not None
                },
                "single_pose_only": [
                    entry.key for entry in ref_consensus.variable
                ][:MAX_MINORITY_REPORTED],
            }
    elif request.reference_fingerprint:
        target = _to_class_keys(request.reference_fingerprint)
        # A hand-quoted fingerprint is names only. The comparison still works;
        # it just cannot say where a missing contact was.
        target_points = {}
        reference = {
            "source": "fingerprint",
            "class_fingerprint": target,
        }
    else:
        target = None
        target_points = {}

    # How many structures each side was folded over, which decides whether the
    # comparison below is the quantity a grader computes or a different one.
    # A hand-quoted fingerprint carries no ensemble at all; it is treated as
    # grader-sized because the caller supplied the target directly and this
    # cannot second-guess where it came from.
    if ref_profiled:
        reference_structures = len(ref_profiled)
    elif request.reference_fingerprint:
        reference_structures = GRADED_ENSEMBLE
    else:
        reference_structures = 0

    # The overlay costs one Kabsch fit over a few dozen CA atoms, which is
    # nothing beside the PLIP runs that just happened, and it is the picture
    # that makes a miss legible. Built here rather than left to a second tool
    # call because it is needed exactly when a comparison goes badly, which is
    # when nobody thinks to ask for it.
    overlay = None
    if request.reference_structures and target_points:
        overlay = await _overlay_against(
            candidate_pdb=request.structures[0].content,
            reference_pdb=request.reference_structures[0].content,
            ligand=request.ligand,
            contact_points=target_points,
        )

    if target is not None:
        comparison = compare(
            class_fingerprint,
            target,
            target_points,
            candidate_structures=len(profiled),
            reference_structures=reference_structures,
        ).to_dict()
        if request.similarity_bar is not None:
            comparison["bar"] = request.similarity_bar
            comparison["clears_bar"] = comparison["similarity"] > request.similarity_bar
            comparison["mismatch_budget"] = mismatch_budget(
                len(target), request.similarity_bar
            )

    logger.info(
        f"Profiled {len(profiled)} structure(s), {len(failed)} failed; "
        f"{len(consensus.conserved)} conserved interactions"
        + (f"; similarity {comparison['similarity']}" if comparison else "")
    )

    return InteractionsResponse(
        success=True,
        structures=profiled,
        consensus=consensus.to_dict(),
        consensus_residues=consensus.residues(),
        class_fingerprint=class_fingerprint,
        contact_points=contact_points,
        point_spread=point_spread,
        comparison=comparison,
        reference=reference,
        overlay=overlay,
        failed=failed,
        families={name: FAMILY_LABELS[name] for name in FAMILIES},
        classes=CLASS_LABELS,
    )


@app.post("/align", response_model=AlignResponse)
async def align_structures(request: AlignRequest):
    """Superpose a candidate complex on a reference one over the shared pocket.

    Two co-folds do not share a coordinate frame, so a candidate's coordinates
    mean nothing against a reference's until the receptors are superposed. This
    fits on the pocket CA atoms, moves the candidate ligand into the reference's
    frame, and reports how far the candidate's nearest atom is from each place
    the reference made a contact.

    Args:
        request: The two complexes, optional ligand designations, and the
            reference contact points to measure against.

    Returns:
        The overlay PDB and a displacement per contact, or an error.
    """
    logger.info(
        f"Aligning a candidate on a reference "
        f"({len(request.contact_points or {})} contact point(s), "
        f"pocket radius {request.pocket_radius} A)"
    )

    for label, text in (
        ("reference_pdb", request.reference_pdb),
        ("candidate_pdb", request.candidate_pdb),
    ):
        if len(text.encode("utf-8")) > MAX_STRUCTURE_BYTES:
            return AlignResponse(
                success=False,
                error=(
                    f"{label} exceeds the "
                    f"{MAX_STRUCTURE_BYTES // (1024 * 1024)}MB limit"
                ),
            )

    try:
        # Both structures are parsed and fitted in full, so this is CPU-bound
        # for long enough to block the loop on a large complex.
        result = await asyncio.to_thread(
            align,
            reference_pdb=to_pdb(request.reference_pdb),
            candidate_pdb=to_pdb(request.candidate_pdb),
            reference_ligand=request.reference_ligand,
            candidate_ligand=request.candidate_ligand,
            contact_points=request.contact_points,
            pocket_radius=request.pocket_radius,
        )
    except (AlignmentError, ConversionError) as exc:
        logger.warning(f"Alignment failed: {exc}")
        return AlignResponse(success=False, error=str(exc))
    except Exception as exc:  # noqa: BLE001 - one bad input must not kill the worker
        logger.exception("Unexpected failure during alignment")
        return AlignResponse(success=False, error=str(exc))

    logger.info(
        f"Aligned on {result.matched_residues} pocket residue(s) at "
        f"{result.rmsd} A RMSD; centroid shift {result.centroid_shift} A"
    )
    return AlignResponse(success=True, **result.to_dict())
