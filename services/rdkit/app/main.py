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

"""FastAPI service for RDKit molecular operations.

This service provides endpoints for:
- Converting SMILES to molecule images
- Validating SMILES strings
- Getting molecule information
"""

import base64
import binascii
import logging
import os
from typing import Any, Optional, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .carve import carve_posed_ligand
from .crystal_ligand import CrystalLigandError, prepare_crystal_ligand
from .constrained_pose import (
    DEFAULT_RMSD_MAX,
    DEFAULT_SEEDS,
    DEFAULT_STRAIN_MAX,
    POSE_CLASH_DISTANCE,
    compute_fragment_pose_drift,
    verify as verify_constrained_pose,
)
from .fragment_link import (
    DEFAULT_RB_MAX,
    analyze as analyze_link_geometry,
    parse_pocket_coords,
)
from .gates import (
    DEFAULT_THRESHOLDS,
    MAX_MOLECULES,
    THRESHOLD_NAMES,
    evaluate as evaluate_gates,
)
from .linker_library import LINKER_LIBRARY, measure_all as measure_linkers
from .pharmacophore import FAMILIES as PHARMACOPHORE_FAMILIES, perceive as perceive_features
from .pharmacophore_screen import (
    DEFAULT_ENGINE as SCREEN_DEFAULT_ENGINE,
    DEFAULT_NUM_CONFORMERS as SCREEN_DEFAULT_NUM_CONFORMERS,
    MAX_MOLECULES as SCREEN_MAX_MOLECULES,
    MAX_NUM_CONFORMERS as SCREEN_MAX_NUM_CONFORMERS,
    available_engines as screen_engines,
    screen as screen_molecules,
)
from .pose_validate import (
    MAX_LIGANDS as POSE_VALIDATE_MAX_LIGANDS,
    validate_poses,
)
from .del_informatics import (
    MAX_ANALYZE_RECORDS as DEL_MAX_ANALYZE,
    MAX_CURATE_RECORDS as DEL_MAX_CURATE,
    analyze_del,
    curate_del,
)
from .molecule import (
    get_molecule_info,
    smiles_to_image_bytes,
    smiles_to_sdf,
    validate_smiles,
)
from .sdf_records import SdfRecordsError, SdfTooLargeError, index_sdf
from .safe_notation import (
    DEFAULT_SLICER,
    SUPPORTED_SLICERS,
    apply_mask,
    safe_to_smiles,
    smiles_to_safe,
)
from .sar_ranking import (
    DEFAULT_FP_SIZE as SAR_DEFAULT_FP_SIZE,
    DEFAULT_K as SAR_DEFAULT_K,
    DEFAULT_RADIUS as SAR_DEFAULT_RADIUS,
    MAX_CANDIDATES as SAR_MAX_CANDIDATES,
    MAX_LABELED as SAR_MAX_LABELED,
    score_against_labeled,
)

# Get log level from environment, default to INFO
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()


class HealthCheckFilter(logging.Filter):
    """Filter to suppress health check access logs at INFO level.
    
    Health check heartbeats are only logged at DEBUG level to reduce noise.
    The initial "service online" message is always logged at INFO.
    """
    
    def filter(self, record: logging.LogRecord) -> bool:
        # Check if this is a uvicorn access log for /health endpoint
        message = record.getMessage()
        if "/health" in message and "GET" in message:
            # Only show health check access logs at DEBUG level
            return LOG_LEVEL == "DEBUG"
        return True


# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Apply health check filter to uvicorn access logger
uvicorn_access_logger = logging.getLogger("uvicorn.access")
uvicorn_access_logger.addFilter(HealthCheckFilter())

# Track if initial health check has been logged
_health_initialized = False


app = FastAPI(
    title="RDKit Service",
    description="Molecular operations service using RDKit",
    version="1.0.0",
)


# SMDD-Bench Fragment Assembly gives one or two fragments. The bound is higher so
# a caller exploring a multi-fragment merge is not blocked, and finite so a
# thousand-fragment request cannot turn into a quadratic pair enumeration.
MAX_FRAGMENTS = 8

# Candidates per constrained-pose request. Each one costs a restrained embedding
# and two force-field minimisations -- tens of milliseconds to a second -- so this
# is a latency bound, and a caller with hundreds of candidates is expected to
# chunk. The sandbox helper does.
MAX_CANDIDATES = 64


class SmilesToImageRequest(BaseModel):
    """Request model for SMILES to image conversion."""
    smiles: str = Field(..., description="SMILES string of the molecule")
    width: int = Field(default=400, ge=100, le=2000, description="Image width in pixels")
    height: int = Field(default=400, ge=100, le=2000, description="Image height in pixels")


class SmilesToImageResponse(BaseModel):
    """Response model for SMILES to image conversion.

    The PNG travels inline as base64 rather than as a URL to a file this service
    wrote. The caller is expected to store the decoded bytes as a `png` data
    artifact, which is what makes the depiction readable from any api replica.
    """
    success: bool
    image_base64: Optional[str] = None
    content_type: Optional[str] = None
    error: Optional[str] = None


class ValidateSmilesRequest(BaseModel):
    """Request model for SMILES validation."""
    smiles: str = Field(..., description="SMILES string to validate")


class ValidateSmilesResponse(BaseModel):
    """Response model for SMILES validation."""
    valid: bool
    error: Optional[str] = None


class MoleculeInfoRequest(BaseModel):
    """Request model for molecule info (accepts SMILES or SDF/MOL block)."""
    smiles: Optional[str] = Field(default=None, description="SMILES string of the molecule")
    sdf: Optional[str] = Field(default=None, description="Optional SDF / MOL block of the molecule")


class MoleculeInfoResponse(BaseModel):
    """Response model for molecule info."""
    success: bool
    info: Optional[dict] = None
    error: Optional[str] = None


class SmilesToSdfRequest(BaseModel):
    """Request model for SMILES to SDF conversion."""
    smiles: str = Field(..., description="SMILES string of the molecule")
    optimize: bool = Field(default=True, description="Optimize 3D geometry with force field")


class SmilesToSdfResponse(BaseModel):
    """Response model for SMILES to SDF conversion."""
    success: bool
    sdf: Optional[str] = None
    error: Optional[str] = None


class SmilesToSafeRequest(BaseModel):
    """Request model for SMILES to SAFE conversion."""
    smiles: str = Field(..., description="SMILES string of the molecule")
    slicer: str = Field(
        default=DEFAULT_SLICER,
        description=f"Fragmentation algorithm: {', '.join(SUPPORTED_SLICERS)}",
    )
    mask_min: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "With mask_max, replace the terminal fragment with a GenMol "
            "generation mask [*{min-max}]"
        ),
    )
    mask_max: Optional[int] = Field(
        default=None, ge=1, description="Upper bound of the generation mask"
    )


class SmilesToSafeResponse(BaseModel):
    """Response model for SMILES to SAFE conversion."""
    success: bool
    safe: Optional[str] = None
    num_fragments: Optional[int] = None
    fragmented: Optional[bool] = None
    masked: bool = False
    slicer_used: Optional[str] = None
    replaced_fragment: Optional[str] = None
    error: Optional[str] = None


class SafeToSmilesRequest(BaseModel):
    """Request model for SAFE to SMILES conversion."""
    safe: str = Field(..., description="SAFE fragment notation string")


class SafeToSmilesResponse(BaseModel):
    """Response model for SAFE to SMILES conversion."""
    success: bool
    smiles: Optional[str] = None
    error: Optional[str] = None


class MoleculeGatesRequest(BaseModel):
    """Request model for drug-likeness gate evaluation."""
    smiles: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_MOLECULES,
        description="SMILES strings to score",
    )
    thresholds: Optional[dict] = Field(
        default=None,
        description=(
            "Overrides for the default threshold panel. A null value disables "
            f"that gate. Recognized names: {', '.join(THRESHOLD_NAMES)}"
        ),
    )
    reference_smiles: str = Field(
        default="",
        description="Molecule that the similarity and scaffold gates measure against",
    )
    forbidden_smarts: Optional[list[Union[str, dict[str, str]]]] = Field(
        default=None,
        description=(
            "Substructure SMARTS patterns (or {'name', 'smarts'} objects) that "
            "must NOT match (e.g. non-quinazoline scaffold exclusion)."
        ),
    )
    required_smarts: Optional[list[Union[str, dict[str, str]]]] = Field(
        default=None,
        description=(
            "Substructure SMARTS patterns (or {'name', 'smarts'} objects) that "
            "MUST all match (e.g. mandatory warhead or pharmacophore core)."
        ),
    )


class MoleculeGatesResponse(BaseModel):
    """Response model for drug-likeness gate evaluation."""
    success: bool
    results: Optional[list[dict]] = None
    invalid_smiles: Optional[list[str]] = None
    thresholds: Optional[dict] = None
    unknown_thresholds: Optional[list[str]] = None
    reference_smiles: Optional[str] = None
    reference_scaffold: Optional[str] = None
    forbidden_smarts: Optional[list[dict[str, str]]] = None
    required_smarts: Optional[list[dict[str, str]]] = None
    error: Optional[str] = None


class LinkGeometryRequest(BaseModel):
    """Request model for fragment exit-vector geometry."""

    fragment_sdfs: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_FRAGMENTS,
        description=(
            "One SDF block per fragment, each carrying the pose the fragment has "
            "to keep. Two fragments is a linking task; one is a growth task"
        ),
    )
    pocket_pdb: str = Field(
        default="",
        description=(
            "Receptor PDB. Without it, free depth and tube clearance come back "
            "null and the geometry is topological only"
        ),
    )
    target_points: Optional[list[list[float]]] = Field(
        default=None,
        description=(
            "Hotspot coordinates to aim growth vectors at, typically probe_grid "
            "minima. On a two-fragment task the partner fragment is used instead"
        ),
    )
    max_sites_per_fragment: int = Field(
        default=12, ge=1, le=64, description="Substitutable sites reported per fragment"
    )
    max_pairs: int = Field(
        default=10, ge=1, le=100, description="Candidate site pairs reported, best first"
    )
    rb_max: int = Field(
        default=DEFAULT_RB_MAX,
        ge=1,
        le=50,
        description="Rotatable-bond ceiling the assembled molecule must respect",
    )
    assemble_candidates: bool = Field(
        default=False,
        description=(
            "Also return complete candidate SMILES built from the measured linker "
            "library, which needs no generative model"
        ),
    )
    max_candidates_per_pair: int = Field(
        default=6, ge=1, le=32, description="Library entries assembled per pair"
    )
    rigid_linkers_only: bool = Field(
        default=False,
        description="Restrict library matches to the rigid entries",
    )


class LinkGeometryResponse(BaseModel):
    """Response model for fragment exit-vector geometry."""

    success: bool
    fragments: Optional[list[dict]] = None
    pairs: Optional[list[dict]] = None
    candidates: Optional[list[dict]] = None
    growth: Optional[dict] = None
    fragment_separation: Optional[list[dict]] = None
    rotatable_bonds_used: Optional[int] = None
    rb_headroom: Optional[int] = None
    rb_max: Optional[int] = None
    pocket_atoms: Optional[int] = None
    warnings: Optional[list[str]] = None
    error: Optional[str] = None


class CarveRequest(BaseModel):
    """Request model for carving a posed ligand into fragments."""

    complex_pdb: str = Field(
        ...,
        description=(
            "The complex, as PDB text, carrying the ligand whose pose is the "
            "specification"
        ),
    )
    ligand_chain: str = Field(
        default="L",
        min_length=1,
        max_length=1,
        description="Chain the ligand sits on; a co-folded complex usually uses 'L'",
    )
    template_smiles: str = Field(
        default="",
        description=(
            "SMILES or SDF molblock to restore the bond orders a PDB block cannot "
            "carry. Without it an aromatic ring reads as alternating singles and "
            "BRICS finds no cut points"
        ),
    )
    contacts: Optional[list[dict]] = Field(
        default=None,
        description=(
            "Interaction records with 'key' and optionally 'ligand_point', as "
            "plip_interactions reports them. Placed on the piece holding the atom "
            "nearest the point"
        ),
    )
    contact_keys: Optional[list[str]] = Field(
        default=None,
        description=(
            "Bare interaction keys like 'A:188:hbond', placed on the piece "
            "reaching closest to that residue in this complex. Coarser than a "
            "point and needs no coordinates carried over"
        ),
    )
    min_heavy_atoms: int = Field(
        default=3,
        ge=1,
        le=40,
        description="Pieces below this are reported as remnants, not as fragments",
    )


class CarveResponse(BaseModel):
    """Response model for carving a posed ligand."""

    success: bool
    ligand_identifier: Optional[str] = None
    ligand_smiles: Optional[str] = None
    ligand_heavy_atoms: Optional[int] = None
    cut_scheme: Optional[str] = None
    bonds_cut: Optional[int] = None
    pieces: Optional[list[dict]] = None
    remnants: Optional[list[dict]] = None
    contact_bearing: Optional[list[int]] = None
    contact_piece_gaps: Optional[list[dict]] = None
    unattributed_contacts: Optional[list[str]] = None
    oversized_pieces: Optional[list[int]] = None
    warnings: Optional[list[str]] = None
    error: Optional[str] = None


class CrystalLigandRequest(BaseModel):
    """Request model for turning a ligand residue into an MD-ready molecule."""

    structure_pdb: str = Field(..., description="The structure holding the ligand, as PDB text")
    resname: str = Field(..., min_length=1, max_length=3, description="The ligand's residue name")
    chain: Optional[str] = Field(default=None, min_length=1, max_length=1)
    resnum: Optional[int] = None
    altloc: Optional[str] = Field(
        default=None, min_length=1, max_length=1,
        description="Alternate conformation to use; default the one with the highest occupancy",
    )
    template: str = Field(
        default="",
        description=(
            "The compound as an SDF molblock or a SMILES, to take bond orders from. Required when the "
            "residue has no hydrogens; checked against them when it does"
        ),
    )
    template_source: str = Field(default="", description="Where the template came from, for the report")
    expected_charge: Optional[int] = Field(
        default=None, ge=-8, le=8,
        description="The compound's net charge; 0 is assumed when not given and the residue has hydrogens",
    )


class CrystalLigandResponse(BaseModel):
    """Response model: the molecule and its report, or the reason it cannot be made."""

    success: bool
    sdf: Optional[str] = None
    smiles: Optional[str] = None
    inchikey: Optional[str] = None
    formula: Optional[str] = None
    formal_charge: Optional[int] = None
    charged_atoms: Optional[list[str]] = None
    heavy_atoms: Optional[int] = None
    num_atoms: Optional[int] = None
    stereocentres: Optional[dict[str, str]] = None
    source: Optional[str] = None
    residue: Optional[dict] = None
    altlocs: Optional[list[dict]] = None
    checks: Optional[list[dict]] = None
    warnings: Optional[list[str]] = None
    other_heterogens: Optional[dict[str, int]] = None
    atoms: Optional[list[dict]] = None
    status: Optional[str] = None
    details: Optional[dict] = None
    error: Optional[str] = None


class ConstrainedPoseRequest(BaseModel):
    """Request model for constrained-pose verification."""

    smiles: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_CANDIDATES,
        description="Candidate molecules to verify against the fragment poses",
    )
    fragment_sdfs: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_FRAGMENTS,
        description="One SDF block per fragment, carrying the pose that must be held",
    )
    pocket_pdb: str = Field(
        default="",
        description=(
            "Receptor PDB. Without it no clash check runs, and a candidate "
            "threading the protein wall will verify"
        ),
    )
    num_seeds: int = Field(
        default=DEFAULT_SEEDS,
        ge=1,
        le=16,
        description="Independent restrained-embedding attempts per candidate",
    )
    strain_max: Optional[float] = Field(
        default=DEFAULT_STRAIN_MAX,
        ge=0.0,
        description=(
            "Strain ceiling in kcal/mol relative to the free minimum, or null to "
            "report strain without judging it"
        ),
    )
    rmsd_max: float = Field(
        default=DEFAULT_RMSD_MAX,
        gt=0.0,
        description="Per-fragment deviation ceiling in Angstroms",
    )
    clash_distance: float = Field(
        default=POSE_CLASH_DISTANCE,
        gt=0.0,
        description="Protein contact distance below which an atom counts as clashing",
    )
    include_poses: bool = Field(
        default=True,
        description="Return the minimised pose SDF per candidate",
    )


class ConstrainedPoseResponse(BaseModel):
    """Response model for constrained-pose verification."""

    success: bool
    results: Optional[list[dict]] = None
    num_verified: Optional[int] = None
    pocket_atoms: Optional[int] = None
    thresholds: Optional[dict] = None
    error: Optional[str] = None


class FragmentPoseDriftRequest(BaseModel):
    """Request model for pocket-CA aligned fragment pose drift against a complex."""

    complex_structure: str = Field(..., description="Predicted complex in mmCIF or PDB format")
    fragment_sdfs: list[str] = Field(..., min_length=1, max_length=MAX_FRAGMENTS)
    pocket_pdb: str = Field(..., description="Reference pocket PDB defining the fragment frame")
    template_smiles: Optional[str] = Field(default=None, description="Ligand SMILES for bond-order assignment")
    pocket_contacts: Optional[list[list[Any]]] = Field(
        default=None, description="Optional list of [chain, resnum] pairs for pocket CA alignment"
    )
    ligand_chain: Optional[str] = Field(default=None, description="Optional ligand chain ID")


class FragmentPoseDriftResponse(BaseModel):
    """Response model for pocket-CA aligned fragment pose drift."""

    success: bool
    pocket_ca_rmsd: Optional[float] = None
    num_aligned_ca: Optional[int] = None
    used_pocket_contacts: Optional[bool] = None
    per_fragment: Optional[list[dict]] = None
    max_fragment_rmsd: Optional[float] = None
    all_within_2A: Optional[bool] = None
    error: Optional[str] = None


@app.get("/health")
async def health():
    """Health check endpoint."""
    global _health_initialized
    
    if not _health_initialized:
        logger.info("RDKit service is online and healthy")
        _health_initialized = True
    else:
        logger.debug("Health check heartbeat")
    
    return {"status": "healthy", "service": "rdkit"}


@app.post("/smiles-to-image", response_model=SmilesToImageResponse)
async def convert_smiles_to_image(request: SmilesToImageRequest):
    """Convert a SMILES string to a PNG image.
    
    The image is returned inline as base64; nothing is written to disk.
    
    Args:
        request: Contains SMILES string and optional image dimensions.
        
    Returns:
        Response with base64-encoded PNG bytes or an error message.
    """
    logger.info(f"Converting SMILES to image: {request.smiles}")
    
    image_bytes, error = smiles_to_image_bytes(
        smiles=request.smiles,
        size=(request.width, request.height),
    )
    
    if error:
        logger.error(f"SMILES to image failed: {error}")
        return SmilesToImageResponse(
            success=False,
            error=error,
        )
    
    logger.info(f"Image generated successfully: {len(image_bytes)} bytes")
    
    return SmilesToImageResponse(
        success=True,
        image_base64=base64.b64encode(image_bytes).decode("ascii"),
        content_type="image/png",
    )


@app.post("/validate", response_model=ValidateSmilesResponse)
async def validate_smiles_endpoint(request: ValidateSmilesRequest):
    """Validate a SMILES string.
    
    Args:
        request: Contains SMILES string to validate.
        
    Returns:
        Response indicating if SMILES is valid.
    """
    is_valid, error = validate_smiles(request.smiles)
    return ValidateSmilesResponse(valid=is_valid, error=error)


@app.post("/molecule-info", response_model=MoleculeInfoResponse)
async def get_molecule_info_endpoint(request: MoleculeInfoRequest):
    """Get information about a molecule from its SMILES.
    
    Returns molecular properties like:
    - Molecular weight
    - Formula
    - Number of atoms, bonds, rings
    - LogP, TPSA, etc.
    
    Args:
        request: Contains SMILES string.
        
    Returns:
        Response with molecule information or error.
    """
    info, error = get_molecule_info(smiles=request.smiles, sdf=request.sdf)
    
    if error:
        return MoleculeInfoResponse(success=False, error=error)
    
    return MoleculeInfoResponse(success=True, info=info)


@app.get("/gate-defaults")
async def gate_defaults():
    """Report the default threshold panel and every overridable name.

    Exposed so a caller can show the bounds it is about to apply without
    duplicating them, and so drift between the service and its callers is
    visible rather than silent.
    """
    return {
        "defaults": DEFAULT_THRESHOLDS,
        "threshold_names": list(THRESHOLD_NAMES),
        "max_molecules": MAX_MOLECULES,
    }


@app.post("/molecule-gates", response_model=MoleculeGatesResponse)
async def molecule_gates(request: MoleculeGatesRequest):
    """Score molecules against the drug-likeness panel.

    Returns the physical property panel, synthetic accessibility, structural
    alerts, similarity to an optional reference, and a per-gate pass/fail
    verdict for each molecule.

    Args:
        request: SMILES list, optional threshold overrides, optional reference.

    Returns:
        Response with one result per parseable molecule, or an error.
    """
    logger.info(
        f"Evaluating gates for {len(request.smiles)} molecule(s) "
        f"(reference={'yes' if request.reference_smiles else 'no'})"
    )

    report, error = evaluate_gates(
        smiles_list=request.smiles,
        thresholds=request.thresholds,
        reference_smiles=request.reference_smiles,
        forbidden_smarts=request.forbidden_smarts,
        required_smarts=request.required_smarts,
    )

    if error or report is None:
        logger.error(f"Gate evaluation failed: {error}")
        return MoleculeGatesResponse(success=False, error=error)

    passed = sum(1 for result in report.results if result["passed"])
    logger.info(
        f"Gate evaluation complete: {passed}/{len(report.results)} passed, "
        f"{len(report.invalid_smiles)} unparseable"
    )

    return MoleculeGatesResponse(
        success=True,
        results=report.results,
        invalid_smiles=report.invalid_smiles,
        thresholds=report.thresholds,
        unknown_thresholds=report.unknown_thresholds,
        reference_smiles=report.reference_smiles,
        reference_scaffold=report.reference_scaffold,
        forbidden_smarts=report.forbidden_smarts or None,
        required_smarts=report.required_smarts or None,
    )


@app.get("/linker-library")
async def linker_library():
    """The curated linker library, with every span and cost measured on request.

    Exposed so a caller can see the same numbers the pair matcher uses, and so a
    model writing its own candidates in the sandbox can pick a bridge by span
    without guessing. The first call pays for the conformer embeddings; every
    call after it is served from the process cache.
    """
    geometries = measure_linkers()
    return {
        "linkers": [
            {
                **geometries[entry.name].as_dict(),
                "smiles": entry.smiles,
                "family": entry.family,
                "rigid": entry.rigid,
                "note": entry.note,
            }
            for entry in LINKER_LIBRARY
            if entry.name in geometries
        ],
        "unmeasurable": [
            entry.name for entry in LINKER_LIBRARY if entry.name not in geometries
        ],
    }


@app.post("/link-geometry", response_model=LinkGeometryResponse)
async def link_geometry(request: LinkGeometryRequest):
    """Find where posed fragments can be substituted, and what could bridge them.

    Reports substitutable sites with their outward vectors and the free depth in
    front of each, ranked pairs with the anchor separation, exit-vector angle and
    tube clearance between them, the linker atom-count window that spans the gap,
    the rotatable-bond headroom left under the gate, GenMol templates in both
    accepted encodings, and -- on request -- assembled candidate SMILES from the
    measured linker library.

    Args:
        request: Fragment SDFs, optional pocket, and reporting bounds.

    Returns:
        Response with the geometry report, or an error.
    """
    logger.info(
        f"Link geometry for {len(request.fragment_sdfs)} fragment(s) "
        f"(pocket={'yes' if request.pocket_pdb else 'no'}, "
        f"assemble={request.assemble_candidates})"
    )

    report, error = analyze_link_geometry(
        fragment_sdfs=request.fragment_sdfs,
        pocket_pdb=request.pocket_pdb,
        target_points=request.target_points,
        max_sites_per_fragment=request.max_sites_per_fragment,
        max_pairs=request.max_pairs,
        rb_max=request.rb_max,
        assemble_candidates=request.assemble_candidates,
        max_candidates_per_pair=request.max_candidates_per_pair,
        rigid_linkers_only=request.rigid_linkers_only,
    )

    if error or report is None:
        logger.error(f"Link geometry failed: {error}")
        return LinkGeometryResponse(success=False, error=error)

    logger.info(
        f"Link geometry complete: {len(report['pairs'])} pair(s), "
        f"{len(report['candidates'])} assembled candidate(s), "
        f"rb_headroom={report['rb_headroom']}"
    )
    return LinkGeometryResponse(success=True, **report)


@app.post("/carve-ligand", response_model=CarveResponse)
async def carve_ligand(request: CarveRequest):
    """Cut a posed ligand into fragments that keep their coordinates.

    The operation a scaffold hop actually needs: hold the groups that make the
    contacts where they sit, and let ``/link-geometry`` and ``/constrained-pose``
    build a new scaffold between them. Every piece comes back as a posed SDF,
    with the contacts whose ligand point falls inside it, so the caller can pick
    which pieces earn their place rather than being told.

    Args:
        request: The complex, the ligand's chain, an optional bond-order
            template and optional interaction records to attribute.

    Returns:
        Response with every piece, or an error.
    """
    logger.info(
        f"Carving the ligand on chain {request.ligand_chain} "
        f"({len(request.contacts or [])} contact(s) to attribute, "
        f"template={'yes' if request.template_smiles else 'no'})"
    )

    report, error = carve_posed_ligand(
        complex_pdb=request.complex_pdb,
        ligand_chain=request.ligand_chain,
        template_smiles=request.template_smiles or None,
        contacts=request.contacts,
        contact_keys=request.contact_keys,
        min_heavy_atoms=request.min_heavy_atoms,
    )

    if error or report is None:
        logger.error(f"Carve failed: {error}")
        return CarveResponse(success=False, error=error)

    logger.info(
        f"Carve complete: {len(report['pieces'])} piece(s) by {report['cut_scheme']}, "
        f"{len(report['contact_bearing'])} carrying contacts"
    )
    return CarveResponse(success=True, **report)


@app.post("/crystal-ligand", response_model=CrystalLigandResponse)
async def crystal_ligand(request: CrystalLigandRequest):
    """A ligand residue of a structure as a molecule with every hydrogen, in its crystal pose.

    Bond orders come from a template or, when the residue carries all its
    hydrogens, from rdDetermineBonds. A refusal is a normal answer: ``status``
    says what is missing (a template, the net charge, the right copy) so the
    caller can ask for it.

    Args:
        request: The structure, which residue (and altloc), an optional template
            and the expected net charge.

    Returns:
        Response with the SDF and its report, or the status and reason.
    """
    logger.info(
        f"Preparing crystal ligand {request.resname} {request.chain or ''}{request.resnum or ''} "
        f"(template={'yes' if request.template else 'no'}, expected_charge={request.expected_charge})"
    )
    try:
        prepared = prepare_crystal_ligand(
            structure_pdb=request.structure_pdb,
            resname=request.resname,
            chain=request.chain,
            resnum=request.resnum,
            altloc=request.altloc,
            template=request.template or None,
            template_source=request.template_source,
            expected_charge=request.expected_charge,
        )
    except CrystalLigandError as exc:
        logger.info(f"Crystal ligand refused ({exc.status}): {exc}")
        return CrystalLigandResponse(success=False, status=exc.status, error=str(exc), details=exc.details)
    report = prepared.report()
    logger.info(f"Crystal ligand ready: {report['formula']}, charge {report['formal_charge']}, {report['source']}")
    return CrystalLigandResponse(success=True, status="ok", **report)


@app.post("/constrained-pose", response_model=ConstrainedPoseResponse)
async def constrained_pose(request: ConstrainedPoseRequest):
    """Check whether candidates can hold their fragments where they were posed.

    Per candidate: the disjoint substructure assignment SMDD-Bench's gates 2 and 3
    ask for, a restrained embedding that pins every fragment atom to its input
    coordinate, a force-field minimisation with those atoms fixed, the strain that
    arrangement costs against the molecule's own free minimum, the closest
    approach to the protein, the per-fragment deviation, and the resulting pose.

    A candidate that cannot be embedded at all is the cleanest rejection there is:
    its topology cannot bridge those poses.

    Args:
        request: Candidate SMILES, fragment SDFs, optional pocket, thresholds.

    Returns:
        Response with one result per candidate, or an error if the input is unusable.
    """
    logger.info(
        f"Constrained pose for {len(request.smiles)} candidate(s) against "
        f"{len(request.fragment_sdfs)} fragment(s) "
        f"(pocket={'yes' if request.pocket_pdb else 'no'})"
    )

    results, error = verify_constrained_pose(
        smiles=request.smiles,
        fragment_sdfs=request.fragment_sdfs,
        pocket_pdb=request.pocket_pdb,
        num_seeds=request.num_seeds,
        strain_max=request.strain_max,
        rmsd_max=request.rmsd_max,
        clash_distance=request.clash_distance,
    )

    if error or results is None:
        logger.error(f"Constrained pose failed: {error}")
        return ConstrainedPoseResponse(success=False, error=error)

    verified = sum(1 for result in results if result.verified)
    logger.info(f"Constrained pose complete: {verified}/{len(results)} verified")

    return ConstrainedPoseResponse(
        success=True,
        results=[result.as_dict(include_pose=request.include_poses) for result in results],
        num_verified=verified,
        pocket_atoms=len(parse_pocket_coords(request.pocket_pdb)) if request.pocket_pdb else 0,
        thresholds={
            "strain_max": request.strain_max,
            "rmsd_max": request.rmsd_max,
            "clash_distance": request.clash_distance,
            "num_seeds": request.num_seeds,
        },
    )


@app.post("/fragment-pose-drift", response_model=FragmentPoseDriftResponse)
async def fragment_pose_drift(request: FragmentPoseDriftRequest):
    """Compute pocket-CA aligned per-fragment heavy-atom RMSD for a predicted complex."""
    contacts = None
    if request.pocket_contacts:
        contacts = [
            (str(pair[0]), int(pair[1]))
            for pair in request.pocket_contacts
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        ]
    report, error = compute_fragment_pose_drift(
        complex_structure=request.complex_structure,
        fragment_sdfs=request.fragment_sdfs,
        pocket_pdb=request.pocket_pdb,
        template_smiles=request.template_smiles,
        pocket_contacts=contacts,
        ligand_chain=request.ligand_chain,
    )
    if error or report is None:
        return FragmentPoseDriftResponse(success=False, error=error or "pose drift computation failed")
    return FragmentPoseDriftResponse(success=True, **report)


@app.post("/smiles-to-sdf", response_model=SmilesToSdfResponse)
async def convert_smiles_to_sdf(request: SmilesToSdfRequest):
    """Convert a SMILES string to SDF format with 3D coordinates.
    
    Generates a 3D conformer suitable for molecular visualization
    in tools like Molstar.
    
    Args:
        request: Contains SMILES string and optimization options.
        
    Returns:
        Response with SDF string or error message.
    """
    logger.info(f"Converting SMILES to SDF: {request.smiles}")
    
    sdf, error = smiles_to_sdf(
        smiles=request.smiles,
        optimize=request.optimize,
    )
    
    if error:
        logger.error(f"SMILES to SDF failed: {error}")
        return SmilesToSdfResponse(success=False, error=error)
    
    logger.info("SDF generated successfully")
    return SmilesToSdfResponse(success=True, sdf=sdf)


@app.post("/smiles-to-safe", response_model=SmilesToSafeResponse)
async def convert_smiles_to_safe(request: SmilesToSafeRequest):
    """Encode a SMILES string as SAFE fragment notation.

    When both mask bounds are given, the terminal fragment is replaced by a
    GenMol generation mask, producing a scaffold-decoration input in one call.

    Args:
        request: Contains SMILES string, slicer choice and optional mask bounds.

    Returns:
        Response with the SAFE string or error message.
    """
    logger.info(f"Encoding SMILES as SAFE (slicer={request.slicer}): {request.smiles}")

    safe_str, error, fragmented, slicer_used = smiles_to_safe(
        smiles=request.smiles,
        slicer=request.slicer,
    )

    if error:
        logger.error(f"SAFE encoding failed: {error}")
        return SmilesToSafeResponse(success=False, error=error)

    # A mask needs both bounds; one alone is a caller mistake worth reporting
    # rather than silently ignoring.
    if (request.mask_min is None) != (request.mask_max is None):
        return SmilesToSafeResponse(
            success=False,
            error="mask_min and mask_max must be provided together",
        )

    masked = False
    replaced_fragment = None
    if request.mask_min is not None and request.mask_max is not None:
        masked_str, replaced_fragment, mask_error = apply_mask(
            safe_str, request.mask_min, request.mask_max
        )
        if mask_error:
            logger.error(f"SAFE masking failed: {mask_error}")
            return SmilesToSafeResponse(success=False, error=mask_error)
        safe_str = masked_str
        masked = True

    # Fragment count excludes the mask token, which is a placeholder rather
    # than a fragment of the input molecule.
    num_fragments = len(safe_str.split(".")) - (1 if masked else 0)

    logger.info(
        f"SAFE encoded successfully ({num_fragments} fragments, "
        f"slicer={slicer_used}, masked={masked})"
    )
    return SmilesToSafeResponse(
        success=True,
        safe=safe_str,
        num_fragments=num_fragments,
        fragmented=fragmented,
        masked=masked,
        slicer_used=slicer_used,
        replaced_fragment=replaced_fragment,
    )


@app.post("/safe-to-smiles", response_model=SafeToSmilesResponse)
async def convert_safe_to_smiles(request: SafeToSmilesRequest):
    """Decode SAFE fragment notation back to canonical SMILES.

    Args:
        request: Contains the SAFE string.

    Returns:
        Response with the canonical SMILES or error message.
    """
    logger.info(f"Decoding SAFE to SMILES: {request.safe}")

    smiles, error = safe_to_smiles(request.safe)

    if error:
        logger.error(f"SAFE decoding failed: {error}")
        return SafeToSmilesResponse(success=False, error=error)

    logger.info("SAFE decoded successfully")
    return SafeToSmilesResponse(success=True, smiles=smiles)


class SdfRecordsRequest(BaseModel):
    """An SDF payload to index."""
    # Base64 because offsets are byte offsets, and a JSON string would have
    # forced the file through a text encoding first.
    sdf_base64: str = Field(..., description="The SDF file, base64-encoded")


class SdfRecordModel(BaseModel):
    record: int
    byte_start: int
    byte_end: int
    name: str
    smiles: Optional[str] = None
    inchikey: Optional[str] = None
    num_heavy_atoms: Optional[int] = None
    num_fragments: Optional[int] = None
    has_3d: bool = False
    error: Optional[str] = None
    properties: dict[str, str] = Field(default_factory=dict)


class SdfRecordsResponse(BaseModel):
    success: bool
    num_records: int = 0
    kind: Optional[str] = None
    records: list[SdfRecordModel] = Field(default_factory=list)
    error: Optional[str] = None


@app.post("/sdf-records", response_model=SdfRecordsResponse)
def sdf_records(request: SdfRecordsRequest):
    """Locate and describe every record of an SDF.

    Synchronous so FastAPI runs it on a worker thread: a large library is
    seconds of RDKit work that would otherwise stall every other request.
    """
    try:
        data = base64.b64decode(request.sdf_base64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=400, detail=f"sdf_base64 is not valid base64: {exc}")

    try:
        index = index_sdf(data)
    except SdfTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except SdfRecordsError as exc:
        logger.warning(f"SDF indexing failed: {exc}")
        return SdfRecordsResponse(success=False, error=str(exc))

    logger.info(f"Indexed SDF: {index.num_records} record(s), kind={index.kind}")
    return SdfRecordsResponse(
        success=True,
        num_records=index.num_records,
        kind=index.kind,
        records=[SdfRecordModel(**vars(record)) for record in index.records],
    )



class PharmacophoreFeaturesRequest(BaseModel):
    """One posed ligand to featurise."""

    ligand_sdf: str = Field(
        ...,
        description=(
            "The posed ligand as SDF, with a 3D conformer. A docked pose or a "
            "ligand carved out of a complex; the first record is used"
        ),
    )
    families: Optional[list[str]] = Field(
        default=None,
        description=(
            "Feature families to perceive, from "
            f"{', '.join(PHARMACOPHORE_FAMILIES)}. All of them by default"
        ),
    )
    include_metal: bool = Field(
        default=False,
        description=(
            "Also report metal-binding groups. Off by default: every thiol and "
            "carboxylate is a zinc binder in a pocket that holds no zinc"
        ),
    )


class PharmacophoreFeatureModel(BaseModel):
    family: str
    type: str
    atom_ids: list[int]
    position: list[float]
    # Aromatics only. A ring engaged face-on and the same ring engaged edge-on
    # are different interactions, and the plane's orientation is the difference.
    normal: Optional[list[float]] = None
    # Unit H-bond vectors: D->H for donors, lone-pair/anti-neighbor vectors for acceptors.
    direction_vectors: Optional[list[list[float]]] = None


class PharmacophoreFeaturesResponse(BaseModel):
    success: bool
    features: list[PharmacophoreFeatureModel] = Field(default_factory=list)
    heavy_atom_positions: list[list[float]] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    num_heavy_atoms: Optional[int] = None
    smiles: Optional[str] = None
    error: Optional[str] = None


@app.post("/pharmacophore-features", response_model=PharmacophoreFeaturesResponse)
def pharmacophore_features(request: PharmacophoreFeaturesRequest):
    """The pharmacophore features a posed ligand presents, where it presents them.

    The ligand half of a structure-based pharmacophore: typed features with the
    position each one occupies in the pose's own frame, plus a ring-plane normal
    for aromatics.

    Donor and acceptor projected points are deliberately not returned. A
    hydrogen bond's direction depends on both partners and this service sees
    one; the caller holds the receptor and can put the projected point on the
    atom the bond actually reaches.

    Synchronous so FastAPI runs it on a worker thread, as `/sdf-records` is.
    """
    report, error = perceive_features(
        request.ligand_sdf,
        families=request.families,
        include_metal=request.include_metal,
    )

    if error or report is None:
        logger.warning(f"Pharmacophore featurisation failed: {error}")
        return PharmacophoreFeaturesResponse(success=False, error=error)

    logger.info(
        f"Perceived {len(report['features'])} pharmacophore feature(s): "
        + ", ".join(f"{k}={v}" for k, v in sorted(report["counts"].items()))
    )
    return PharmacophoreFeaturesResponse(success=True, **report)


class PharmacophoreScreenRequest(BaseModel):
    """A pharmacophore model and the molecules to score against it."""

    model: dict = Field(
        ...,
        description=(
            "The pharmacophore model, as pharmacophore_model stored it: at least "
            "'features' with position, family and tolerance_a, plus optional "
            "'excluded_volumes' and 'min_required_features'"
        ),
    )
    molecules: list[dict] = Field(
        ...,
        description=(
            "Molecules as {'name', 'smiles'} or {'name', 'sdf'}, up to "
            f"{SCREEN_MAX_MOLECULES}"
        ),
    )
    engine: str = Field(
        default=SCREEN_DEFAULT_ENGINE,
        description=(
            "Matching engine. 'rdkit' uses 2D distance-bounds prefiltering followed "
            "by 3D multi-conformer Kabsch alignment with all-atom excluded volumes "
            "and H-bond vector checks; 'pharao' uses multi-conformer Gaussian "
            "volume overlap when installed"
        ),
    )
    num_conformers: int = Field(
        default=SCREEN_DEFAULT_NUM_CONFORMERS,
        ge=1,
        le=SCREEN_MAX_NUM_CONFORMERS,
        description=(
            "Maximum ETKDGv3 conformers to embed per undocked molecule "
            f"(default {SCREEN_DEFAULT_NUM_CONFORMERS}, max {SCREEN_MAX_NUM_CONFORMERS})"
        ),
    )


class PharmacophoreScreenResponse(BaseModel):
    success: bool
    engine: Optional[str] = None
    results: list[dict] = Field(default_factory=list)
    failures: list[dict] = Field(default_factory=list)
    screened: int = 0
    hits: int = 0
    num_features: int = 0
    min_required_features: int = 0
    num_conformers: int = SCREEN_DEFAULT_NUM_CONFORMERS
    dropped_features: list[dict] = Field(default_factory=list)
    available_engines: list[str] = Field(default_factory=list)
    error: Optional[str] = None


@app.post("/pharmacophore-screen", response_model=PharmacophoreScreenResponse)
def pharmacophore_screen(request: PharmacophoreScreenRequest):
    """Score molecules against a 3D pharmacophore.

    For molecules that were never docked, and therefore have no frame to be
    scored in. Embeds a seeded multi-conformer ensemble and aligns onto the
    model frame while enforcing excluded volumes and directional geometry.

    A docked pose does not need this: it is already in the receptor's frame and
    is scored by position in the backend.

    Synchronous so FastAPI runs it on a worker thread; a few hundred molecules
    is seconds to minutes of RDKit work.
    """
    report, error = screen_molecules(
        request.model,
        request.molecules,
        engine=request.engine,
        num_conformers=request.num_conformers,
    )

    if error or report is None:
        logger.warning(f"Pharmacophore screen failed: {error}")
        return PharmacophoreScreenResponse(
            success=False, error=error, available_engines=screen_engines()
        )

    logger.info(
        f"Screened {report['screened']} molecule(s) against "
        f"{report['num_features']} feature(s) with {report['engine']}: "
        f"{report['hits']} hit(s)"
    )
    return PharmacophoreScreenResponse(
        success=True, available_engines=screen_engines(), **report
    )


class PoseValidateRequest(BaseModel):
    """Validate docked poses or predicted protein-ligand complexes with PoseBusters."""

    receptor_pdb: Optional[str] = Field(
        default=None,
        description="Receptor PDB text (batch docking mode; parsed once for all ligands).",
    )
    ligands: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description=(
            "List of ligands [{name, sdf | pdb, template_smiles}] to validate "
            f"against receptor_pdb (max {POSE_VALIDATE_MAX_LIGANDS})."
        ),
    )
    complex_mmcif: Optional[str] = Field(
        default=None,
        description="Predicted complex in mmCIF format (e.g. Boltz-2), split via gemmi.",
    )
    complex_pdb: Optional[str] = Field(
        default=None,
        description="Predicted complex in PDB format (e.g. OpenFold3), split via gemmi.",
    )
    ligand_chains: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description=(
            "Optional list of ligand chain specs [{chain_id, template_smiles, ccd}] "
            "to extract from complex_mmcif / complex_pdb."
        ),
    )
    include_energy_ratio: bool = Field(
        default=True,
        description=(
            "Run PoseBusters' 50-conformer UFF internal-energy check. Set False "
            "for library-scale screening to run fast geometry/steric/overlap checks."
        ),
    )
    timeout_s: Optional[float] = Field(
        default=None,
        gt=0,
        le=600,
        description=(
            "Optional server-side wall-clock budget in seconds; stops cleanly "
            "and returns partial results with truncated=True if reached."
        ),
    )


class PoseValidateResponse(BaseModel):
    success: bool
    total: int = 0
    passed: int = 0
    failed: int = 0
    results: list[dict[str, Any]] = Field(default_factory=list)
    truncated: bool = False
    error: Optional[str] = None


@app.post("/pose-validate", response_model=PoseValidateResponse)
def pose_validate(request: PoseValidateRequest):
    """Run PoseBusters steric and chemical-geometry validation on poses/complexes.

    Synchronous so FastAPI executes it on a worker thread.
    """
    report, error = validate_poses(
        receptor_pdb=request.receptor_pdb,
        ligands=request.ligands,
        complex_mmcif=request.complex_mmcif,
        complex_pdb=request.complex_pdb,
        ligand_chains=request.ligand_chains,
        include_energy_ratio=request.include_energy_ratio,
        timeout_s=request.timeout_s,
    )
    if error or report is None:
        logger.warning("Pose validation failed: %s", error)
        return PoseValidateResponse(success=False, error=error)

    logger.info(
        "Pose validation complete: %d/%d ligand(s) passed%s",
        report["passed"],
        report["total"],
        " (truncated by deadline)" if report.get("truncated") else "",
    )
    return PoseValidateResponse(success=True, **report)


class DelCurateRequest(BaseModel):
    """DEL records for DNA-linker cleavage, methyl-capping, and deduplication."""

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=DEL_MAX_CURATE,
        description="List of {'id', 'smiles', count fields...} records",
    )
    linker_smarts: Optional[list[str]] = Field(
        default=None,
        description="Optional custom DNA-attachment linker SMARTS tried before built-in linkers",
    )
    cap_with_methyl: bool = Field(
        default=True,
        description="Cap cleaved attachment points with -CH3 (True) or -H (False)",
    )
    dedup: bool = Field(
        default=True,
        description="Deduplicate canonical off-DNA SMILES and sum read counts",
    )
    cleave_methylamide_cap: bool = Field(
        default=True,
        description="Cleave terminal N-methylamide DNA-headpiece caps (CNC(=O)-core)",
    )
    reject_non_organic: bool = Field(
        default=True,
        description="Reject structures containing non-organic/metal/lanthanide atoms (e.g., [Dy])",
    )


class DelCurateResponse(BaseModel):
    success: bool
    input_count: int = 0
    valid_count: int = 0
    unique_count: int = 0
    duplicates_merged: int = 0
    linkers_cleaved: int = 0
    count_columns: list[str] = Field(default_factory=list)
    curated: list[dict[str, Any]] = Field(default_factory=list)
    invalid: list[dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


@app.post("/del-curate", response_model=DelCurateResponse)
def del_curate_endpoint(request: DelCurateRequest):
    """Cleave DNA linkers, cap off-DNA structures, and aggregate read counts."""
    report, error = curate_del(
        request.records,
        linker_smarts=request.linker_smarts,
        cap_with_methyl=request.cap_with_methyl,
        dedup=request.dedup,
        cleave_methylamide_cap=request.cleave_methylamide_cap,
        reject_non_organic=request.reject_non_organic,
    )
    if error or report is None:
        logger.warning("DEL curation failed: %s", error)
        return DelCurateResponse(success=False, error=error)
    logger.info(
        "DEL curation complete: %d input -> %d unique (%d linkers cleaved, %d duplicates merged)",
        report["input_count"],
        report["unique_count"],
        report["linkers_cleaved"],
        report["duplicates_merged"],
    )
    return DelCurateResponse(success=True, **report)


class DelAnalyzeRequest(BaseModel):
    """DEL dataset for BRICS synthon enrichment and PU-bagged ML scoring."""

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=DEL_MAX_ANALYZE,
        description="Library records with 'id', 'smiles', 'target_count', optional 'counter_count'/'matrix_count'",
    )
    candidates: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description="Optional external candidates [{'id', 'smiles'}] to score with the PU ensemble",
    )
    enrichment_threshold: Optional[float] = Field(default=None)
    min_target_count: float = Field(default=1.0, ge=0.0)
    selectivity_threshold: float = Field(default=2.0, ge=1.0)
    n_bags: int = Field(default=15, ge=3, le=50)
    cv_folds: int = Field(default=5, ge=2, le=10)
    model_type: str = Field(default="random_forest")
    seed: int = Field(default=42)


class DelAnalyzeResponse(BaseModel):
    success: bool
    summary: dict[str, Any] = Field(default_factory=dict)
    cv_metrics: dict[str, Any] = Field(default_factory=dict)
    selectivity_cv_metrics: Optional[dict[str, Any]] = None
    monosynthons: list[dict[str, Any]] = Field(default_factory=list)
    disynthons: list[dict[str, Any]] = Field(default_factory=list)
    scored_records: list[dict[str, Any]] = Field(default_factory=list)
    scored_candidates: list[dict[str, Any]] = Field(default_factory=list)
    invalid_records: list[dict[str, Any]] = Field(default_factory=list)
    invalid_candidates: list[dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


@app.post("/del-analyze", response_model=DelAnalyzeResponse)
def del_analyze_endpoint(request: DelAnalyzeRequest):
    """BRICS monosynthon/disynthon enrichment + PU-bagged ML with scaffold CV."""
    report, error = analyze_del(
        request.records,
        candidates=request.candidates,
        enrichment_threshold=request.enrichment_threshold,
        min_target_count=request.min_target_count,
        selectivity_threshold=request.selectivity_threshold,
        n_bags=request.n_bags,
        cv_folds=request.cv_folds,
        model_type=request.model_type,
        seed=request.seed,
    )
    if error or report is None:
        logger.warning("DEL analysis failed: %s", error)
        return DelAnalyzeResponse(success=False, error=error)
    logger.info(
        "DEL analysis complete: %d records (%d enriched), %d monosynthons, %d disynthons",
        report["summary"]["total_records"],
        report["summary"]["n_enriched"],
        len(report["monosynthons"]),
        len(report["disynthons"]),
    )
    return DelAnalyzeResponse(success=True, **report)


class SarRankRequest(BaseModel):
    """Labeled active/inactive set and optional candidate molecules to rank."""

    labeled: list[dict] = Field(
        ...,
        description=(
            f"Labeled molecules as {{'id', 'smiles', 'active': bool}}, up to "
            f"{SAR_MAX_LABELED}"
        ),
    )
    candidates: list[dict] = Field(
        default_factory=list,
        description=(
            f"Candidate molecules as {{'id', 'smiles'}}, up to {SAR_MAX_CANDIDATES}"
        ),
    )
    k: int = Field(default=SAR_DEFAULT_K, ge=1, le=50)
    radius: int = Field(default=SAR_DEFAULT_RADIUS, ge=1, le=4)
    fp_size: int = Field(default=SAR_DEFAULT_FP_SIZE)


class SarRankResponse(BaseModel):
    success: bool
    mode: Optional[str] = None
    k: int = SAR_DEFAULT_K
    radius: int = SAR_DEFAULT_RADIUS
    fp_size: int = SAR_DEFAULT_FP_SIZE
    num_labeled_valid: int = 0
    num_actives: int = 0
    num_inactives: int = 0
    invalid_labeled: list[dict] = Field(default_factory=list)
    loo_results: list[dict] = Field(default_factory=list)
    candidate_results: list[dict] = Field(default_factory=list)
    invalid_candidates: list[dict] = Field(default_factory=list)
    error: Optional[str] = None


@app.post("/sar-rank", response_model=SarRankResponse)
def sar_rank(request: SarRankRequest):
    """Morgan-fingerprint k-NN SAR scoring and leave-one-out reference evaluation."""
    report, error = score_against_labeled(
        request.labeled,
        request.candidates,
        k=request.k,
        radius=request.radius,
        fp_size=request.fp_size,
    )
    if error or report is None:
        logger.warning(f"SAR ranking failed: {error}")
        return SarRankResponse(success=False, error=error)

    logger.info(
        f"SAR-ranked {len(report['candidate_results'])} candidate(s) against "
        f"{report['num_actives']} active / {report['num_inactives']} inactive "
        f"(k={report['k']})"
    )
    return SarRankResponse(success=True, **report)


class DensityValidateRequest(BaseModel):
    structure_text: str
    structure_format: Optional[str] = None
    mtz_base64: Optional[str] = None
    map_2fofc_base64: Optional[str] = None
    map_fofc_base64: Optional[str] = None
    f_2fofc_col: Optional[str] = None
    phi_2fofc_col: Optional[str] = None
    f_fofc_col: Optional[str] = None
    phi_fofc_col: Optional[str] = None
    ligand_resname: Optional[str] = None
    ligand_chain: Optional[str] = None
    ligand_resnum: Optional[int] = None
    pocket_radius_a: float = Field(default=5.0, ge=2.0, le=15.0)
    crop_pad_a: float = Field(default=6.0, ge=2.0, le=20.0)
    resolution_a: Optional[float] = Field(default=None, ge=0.5, le=10.0)


@app.post("/density/validate")
def density_validate(request: DensityValidateRequest):
    """Crystallographic 2mFo-DFc / mFo-DFc map generation & real-space validation (gemmi)."""
    from .density import validate_electron_density

    try:
        return validate_electron_density(**request.model_dump())
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:
        logger.exception("Density validation failed")
        return {"success": False, "error": f"Density validation failed: {exc}"}


class EspsimRequest(BaseModel):
    reference: str = Field(..., description="Reference molecule as 3D SDF block or SMILES.")
    candidates: list[dict] = Field(..., description="List of {'id', 'smiles' or 'sdf'} candidates.")
    charge_method: str = Field(default="mmff94")
    metric: str = Field(default="carbo")
    align: str = Field(default="crippen")
    shape_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    esp_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    num_confs: int = Field(default=10, ge=1, le=50)
    include_aligned_sdf: bool = Field(default=False)
    seed: int = Field(default=42)


@app.post("/espsim")
def espsim_endpoint(request: EspsimRequest):
    """Vectorized analytical 3D Shape + Electrostatic Potential similarity (ESP-Sim)."""
    from .espsim import compute_espsim

    try:
        return compute_espsim(**request.model_dump())
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:
        logger.exception("ESP-Sim failed")
        return {"success": False, "error": f"ESP-Sim failed: {exc}"}


@app.get("/chemspace/info")
def chemspace_info(index_dir: Optional[str] = None):
    """Inspect mounted self-hosted open chemical space index."""
    from .chemspace_local import get_local_index, validate_index_dir_under_root

    try:
        safe_dir = validate_index_dir_under_root(index_dir)
        idx = get_local_index(str(safe_dir))
        return idx.info()
    except (FileNotFoundError, ValueError) as exc:
        return {"available": False, "error": str(exc)}


class ChemspaceSearchRequest(BaseModel):
    query: str = Field(..., description="Query SMILES, SMARTS, or 3D SDF block.")
    mode: str = Field(default="similarity_2d", description="similarity_2d | substructure | shape_3d")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1, le=500)
    mw_max: Optional[float] = None
    logp_max: Optional[float] = None
    index_dir: Optional[str] = None


@app.post("/chemspace/search")
def chemspace_search(request: ChemspaceSearchRequest):
    """Query self-hosted permissive local chemical space index (FPSim2 / SubstructLibrary / USRCAT-USearch)."""
    from .chemspace_local import get_local_index, validate_index_dir_under_root

    try:
        safe_dir = validate_index_dir_under_root(request.index_dir)
        idx = get_local_index(str(safe_dir))
        filters = {"mw_max": request.mw_max, "logp_max": request.logp_max}
        mode = request.mode.lower()
        if mode == "similarity_2d":
            hits = idx.search_2d(request.query, threshold=request.threshold, top_k=request.top_k, **filters)
        elif mode == "substructure":
            hits = idx.search_substructure(request.query, top_k=request.top_k, **filters)
        elif mode == "shape_3d":
            hits = idx.search_3d_usrcat(request.query, top_k=request.top_k, **filters)
        else:
            return {"success": False, "error": f"Unsupported mode '{request.mode}'. Use similarity_2d, substructure, or shape_3d."}
        return {"success": True, "mode": mode, "num_hits": len(hits), "hits": hits, "index": idx.info()}
    except FileNotFoundError as exc:
        return {"success": False, "error": str(exc)}
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:
        logger.exception("Local chemspace search failed")
        return {"success": False, "error": f"Local chemspace search failed: {exc}"}


class ChemspaceBuildRequest(BaseModel):
    records: list[dict] = Field(..., max_length=10000)
    output_dir: str
    build_3d_usrcat: bool = Field(default=True)
    catalog_name: str = Field(default="open_custom")
    license_name: str = Field(default="open")


@app.post("/chemspace/build")
def chemspace_build(request: ChemspaceBuildRequest):
    """Build a small self-hosted open catalog index (up to 10k records; excludes Enamine)."""
    from .chemspace_local import build_local_index, validate_index_dir_under_root

    try:
        safe_out = validate_index_dir_under_root(request.output_dir)
        manifest = build_local_index(
            request.records,
            safe_out,
            build_3d_usrcat=request.build_3d_usrcat,
            catalog_name=request.catalog_name,
            license_name=request.license_name,
        )
        return {"success": True, **manifest}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


@app.get("/vsynths/reactions")
def vsynths_reactions():
    """List open 2-component med-chem reactions available for hierarchical V-SYNTHES screening."""
    from .vsynths import list_open_reactions

    return {"success": True, "reactions": list_open_reactions()}


class VsynthsPrepareMelsRequest(BaseModel):
    reaction_ids: Optional[list[str]] = None
    building_blocks: Optional[list[dict]] = None
    max_mels: int = Field(default=200, ge=1, le=2000)
    catalog_dir: Optional[str] = None


@app.post("/vsynths/prepare-mels")
def vsynths_prepare_mels(request: VsynthsPrepareMelsRequest):
    """Stage 1: Build Minimal Enumeration Library (MEL) capped synthons."""
    from .vsynths import prepare_mels

    try:
        return prepare_mels(**request.model_dump())
    except Exception as exc:
        return {"success": False, "error": str(exc)}


class VsynthsTriageRequest(BaseModel):
    receptor_pdb: str
    poses: list[dict]
    min_free_depth_a: float = Field(default=3.5, ge=0.0, le=12.0)
    min_burial: float = Field(default=0.15, ge=0.0, le=1.0)
    top_k: int = Field(default=15, ge=1, le=200)


@app.post("/vsynths/triage-poses")
def vsynths_triage_poses(request: VsynthsTriageRequest):
    """Stage 2: Triage docked MEL poses using fragment_link cone depth & burial."""
    from .vsynths import triage_mel_poses

    try:
        return triage_mel_poses(**request.model_dump())
    except Exception as exc:
        return {"success": False, "error": str(exc)}


class VsynthsEnumerateRequest(BaseModel):
    selected_mels: list[dict]
    building_blocks: Optional[list[dict]] = None
    max_products: int = Field(default=200, ge=1, le=1000)
    forbidden_smarts: Optional[list[Any]] = None
    required_smarts: Optional[list[Any]] = None
    gate_thresholds: Optional[dict] = None
    catalog_dir: Optional[str] = None


@app.post("/vsynths/enumerate")
def vsynths_enumerate(request: VsynthsEnumerateRequest):
    """Stage 3: Enumerate 2-component SMIRKS products and filter with molecule_gates + forbidden_smarts."""
    from .vsynths import enumerate_products

    try:
        return enumerate_products(**request.model_dump())
    except Exception as exc:
        return {"success": False, "error": str(exc)}


class MmpAnalyzeRequest(BaseModel):
    compounds: list[dict]
    max_cuts: int = Field(default=1, ge=1, le=2)
    min_pairs: int = Field(default=1, ge=1, le=50)
    activity_cliff_delta: float = Field(default=1.5, ge=0.1, le=10.0)
    max_transforms: int = Field(default=50, ge=1, le=500)


@app.post("/mmp/analyze")
def mmp_analyze_endpoint(request: MmpAnalyzeRequest):
    """Matched Molecular Pair Analysis using RDKit rdMMPA (pure CPU)."""
    from .sar_cheminf import mmp_analyze

    try:
        return mmp_analyze(**request.model_dump())
    except Exception as exc:
        return {"success": False, "error": str(exc)}


class RgroupDecomposeRequest(BaseModel):
    compounds: list[dict]
    core_smarts: Optional[str] = None


@app.post("/rgroup/decompose")
def rgroup_decompose_endpoint(request: RgroupDecomposeRequest):
    """R-group decomposition using RDKit rdRGroupDecomposition + auto-MCS (pure CPU)."""
    from .sar_cheminf import rgroup_decompose

    try:
        return rgroup_decompose(**request.model_dump())
    except Exception as exc:
        return {"success": False, "error": str(exc)}


class DiversitySelectRequest(BaseModel):
    compounds: list[dict]
    n_pick: int = Field(default=20, ge=1, le=500)
    method: str = Field(default="maxmin")
    butina_cutoff: float = Field(default=0.4, ge=0.05, le=0.95)
    seed_smiles: Optional[list[str]] = None
    max_per_scaffold: Optional[int] = Field(default=None, ge=1, le=100)
    seed: int = Field(default=42)


@app.post("/diversity/select")
def diversity_select_endpoint(request: DiversitySelectRequest):
    """Select chemically diverse subset via MaxMinPicker or Butina clustering (pure CPU)."""
    from .sar_cheminf import select_diverse_compounds

    try:
        return select_diverse_compounds(**request.model_dump())
    except Exception as exc:
        return {"success": False, "error": str(exc)}


class AggregatorsRequest(BaseModel):
    smiles: list[str]
    sim_threshold: float = Field(default=0.65, ge=0.2, le=1.0)


@app.post("/alerts/aggregators")
def aggregators_endpoint(request: AggregatorsRequest):
    """Shoichet colloidal aggregation risk alerts (pure CPU)."""
    from .sar_cheminf import check_aggregators

    try:
        return check_aggregators(request.smiles, sim_threshold=request.sim_threshold)
    except Exception as exc:
        return {"success": False, "error": str(exc)}
