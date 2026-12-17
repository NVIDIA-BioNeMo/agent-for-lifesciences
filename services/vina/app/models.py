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

"""Pydantic models for Vina service request/response types."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from .probe_grid import DEFAULT_PROBES

ScoringFunction = Literal["vina", "vinardo", "ad4"]
SearchMode = Literal["fast", "balance", "detail"]


# =============================================================================
# Receptor Preparation Models
# =============================================================================


class PrepareReceptorRequest(BaseModel):
    """Request model for receptor preparation (PDB to PDBQT)."""

    pdb_content: str = Field(
        ..., description="PDB format string of the receptor protein"
    )
    remove_water: bool = Field(
        default=True, description="Remove water molecules from the structure"
    )
    remove_heteroatoms: bool = Field(
        default=False,
        description="Remove heteroatoms (ligands, cofactors). Keep False to preserve cofactors.",
    )
    ph: float = Field(
        default=7.4,
        ge=0.0,
        le=14.0,
        description="pH for protonation state determination",
    )
    flex_residues: list[str] = Field(
        default_factory=list,
        description=(
            "Optional receptor side chains to make flexible via Meeko Polymer "
            "(e.g. ['A:242'] or ['A/TYR242'])."
        ),
    )


class PrepareReceptorResponse(BaseModel):
    """Response model for receptor preparation."""

    success: bool
    pdbqt: Optional[str] = Field(
        default=None, description="Prepared rigid receptor in PDBQT format"
    )
    flex_pdbqt: Optional[str] = Field(
        default=None,
        description="Prepared flexible side-chain PDBQT when flex_residues were requested",
    )
    num_atoms: Optional[int] = Field(
        default=None, description="Number of atoms in prepared receptor"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if preparation failed"
    )


# =============================================================================
# Ligand Preparation Models
# =============================================================================


class PrepareLigandRequest(BaseModel):
    """Request model for ligand preparation (SDF/MOL to PDBQT)."""

    sdf_content: Optional[str] = Field(
        default=None, description="SDF/MOL format string of the ligand"
    )
    smiles: Optional[str] = Field(
        default=None,
        description="SMILES string (alternative to SDF, will generate 3D coords)",
    )
    add_hydrogens: bool = Field(
        default=True, description="Add hydrogens to the molecule"
    )
    ph: float = Field(
        default=7.4, ge=0.0, le=14.0, description="pH for protonation state"
    )
    ionize: Optional[bool] = Field(
        default=None,
        description=(
            "Apply pH protonation/tautomer preparation via dimorphite_dl before PDBQT conversion. "
            "Defaults to True for SMILES inputs and False for pre-posed 3D SDF inputs."
        ),
    )
    hydrate: bool = Field(
        default=False,
        description="Attach spherical W water pseudo-atoms via Meeko for AD4 hydrated docking",
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Random seed for deterministic 3D embedding from SMILES (0 = random)",
    )


class PrepareLigandResponse(BaseModel):
    """Response model for ligand preparation."""

    success: bool
    pdbqt: Optional[str] = Field(
        default=None, description="Prepared ligand in PDBQT format"
    )
    num_atoms: Optional[int] = Field(
        default=None, description="Number of atoms in prepared ligand"
    )
    num_rotatable_bonds: Optional[int] = Field(
        default=None, description="Number of rotatable bonds (torsions)"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if preparation failed"
    )


# =============================================================================
# Docking Models
# =============================================================================


class PoseConstraint(BaseModel):
    """A required contact between a named receptor atom and the ligand.

    Applied to pose *selection*, not to the search: Vina's sampling usually
    finds the right pose and its scoring function sometimes ranks it well
    down the list. See `app/constraints.py` for the measurement behind that.
    """

    residue_number: int = Field(
        ..., description="Residue number, in this receptor's own numbering"
    )
    atom_names: list[str] = Field(
        default_factory=list,
        description="Receptor atom names, e.g. ['ND2','OD1']. Empty = any atom.",
    )
    chain: Optional[str] = Field(
        default=None, description="Chain id; omit to accept any chain"
    )
    residue_name: Optional[str] = Field(
        default=None,
        description="Expected residue name, e.g. 'ASN'. Checked when given.",
    )
    max_distance: float = Field(
        default=3.5, gt=0, le=15.0, description="Contact distance in Angstroms"
    )
    ligand_elements: list[str] = Field(
        default_factory=lambda: ["N", "O"],
        description=(
            "Ligand element prefixes that may make the contact. Empty means "
            "any heavy atom. Hydrogens never count."
        ),
    )
    label: str = Field(default="", description="Name for this constraint in the output")


#: What to do with poses that fail the constraints. ``report`` annotates and
#: leaves the order alone; ``rank`` promotes the satisfying poses above the
#: rest, so pose 1 becomes the best-scoring pose that makes the contact.
#: Nothing is ever discarded -- a caller that wants only satisfying poses can
#: read ``satisfies_constraints``, and a run where none of them qualify is
#: worth seeing rather than returning as an empty list.
ConstraintMode = Literal["report", "rank"]


class DockRequest(BaseModel):
    """Request model for molecular docking."""

    receptor_pdbqt: str = Field(..., description="Prepared receptor in PDBQT format")
    ligand_pdbqt: str = Field(..., description="Prepared ligand in PDBQT format")

    # Bounding box center coordinates (Angstroms)
    center_x: float = Field(
        ..., description="X coordinate of search box center (Angstroms)"
    )
    center_y: float = Field(
        ..., description="Y coordinate of search box center (Angstroms)"
    )
    center_z: float = Field(
        ..., description="Z coordinate of search box center (Angstroms)"
    )

    # Bounding box dimensions (Angstroms)
    size_x: float = Field(
        default=20.0,
        gt=0,
        le=126.0,
        description="Search box size in X dimension (Angstroms)",
    )
    size_y: float = Field(
        default=20.0,
        gt=0,
        le=126.0,
        description="Search box size in Y dimension (Angstroms)",
    )
    size_z: float = Field(
        default=20.0,
        gt=0,
        le=126.0,
        description="Search box size in Z dimension (Angstroms)",
    )

    # Docking parameters
    exhaustiveness: int = Field(
        default=32,
        ge=1,
        le=64,
        description="Search thoroughness (higher = more accurate but slower)",
    )
    num_modes: int = Field(
        default=9,
        ge=1,
        le=20,
        description="Maximum number of binding poses to generate",
    )
    energy_range: float = Field(
        default=3.0,
        gt=0,
        description="Maximum energy difference from best pose (kcal/mol)",
    )
    score_mode: Literal["search", "local", "score"] = Field(
        default="search",
        description=(
            "What to do with the pose in the ligand PDBQT. 'search' ignores it and "
            "docks globally. 'local' minimises from it and keeps it, for a pose that "
            "already means something -- a constrained embedding, a crystal ligand, a "
            "scaffold hop off a known binder. 'score' evaluates it untouched. The "
            "pose-preserving modes run on CPU Vina and ignore exhaustiveness."
        ),
    )
    pose_constraints: list[PoseConstraint] = Field(
        default_factory=list,
        description=(
            "Contacts a pose must make to count. Applied after docking, to "
            "pose selection rather than to the search."
        ),
    )
    constraint_mode: ConstraintMode = Field(
        default="rank",
        description=(
            "'rank' puts satisfying poses first, so pose 1 and best_affinity "
            "come from the best-scoring pose that makes the contact. "
            "'report' only annotates. Ignored when no constraints are given."
        ),
    )
    flex_pdbqt: Optional[str] = Field(
        default=None,
        description="Optional flexible side-chain PDBQT passed via --flex",
    )
    scoring: ScoringFunction = Field(
        default="vina",
        description="Scoring function: 'vina', 'vinardo', or 'ad4' (uses AutoGrid4 maps)",
    )
    hydrate: bool = Field(
        default=False,
        description="Synthesize AutoDock4 W.map for hydrated docking (requires scoring='ad4')",
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Deterministic random seed passed to Vina/Uni-Dock (0 = random)",
    )
    search_mode: Optional[SearchMode] = Field(
        default=None,
        description="Uni-Dock GPU search preset ('fast', 'balance', 'detail')",
    )


class DockingPose(BaseModel):
    """A single docking pose result."""

    rank: int = Field(..., description="Pose rank (1 = best)")
    affinity: float = Field(
        ..., description="Binding affinity in kcal/mol (more negative = stronger)"
    )
    rmsd_lb: float = Field(default=0.0, description="RMSD lower bound from best pose")
    rmsd_ub: float = Field(default=0.0, description="RMSD upper bound from best pose")
    pdbqt: str = Field(..., description="Pose coordinates in PDBQT format")
    flex_pdbqt: Optional[str] = Field(
        default=None,
        description="Moved flexible receptor side-chain PDBQT (BEGIN_RES..END_RES) when --flex was used",
    )
    retained_waters: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Retained bridging hydrated-docking W water sites (x, y, z, w_energy_kcal_mol, strength) when hydrate=True",
    )
    displaced_waters_count: int = Field(
        default=0,
        description="Count of hydrated-docking W pseudo-atoms displaced into bulk solvent when hydrate=True",
    )
    docked_smiles: Optional[str] = Field(
        default=None,
        description="Canonical isomeric SMILES of the docked protonation/tautomer state",
    )
    formal_charge: Optional[int] = Field(
        default=None,
        description="Net formal charge of the docked microstate",
    )
    satisfies_constraints: Optional[bool] = Field(
        default=None,
        description=(
            "Whether this pose met every pose_constraint; null when none "
            "were requested."
        ),
    )
    constraint_distances: dict[str, Optional[float]] = Field(
        default_factory=dict,
        description=(
            "Closest approach in Angstroms per constraint; null for a "
            "constraint the ligand has no eligible atom for."
        ),
    )
    sdf: Optional[str] = Field(
        default=None,
        description="The whole ligand (all hydrogens, bond orders) at this pose, as SDF; null if it could not be rebuilt",
    )


class DockResponse(BaseModel):
    """Response model for docking results."""

    success: bool
    gpu_accelerated: bool = Field(
        default=False, description="Whether GPU acceleration was used"
    )
    execution_time_ms: int = Field(
        default=0, description="Docking execution time in milliseconds"
    )
    poses: list[DockingPose] = Field(
        default_factory=list, description="List of docking poses, sorted by affinity"
    )
    best_affinity: Optional[float] = Field(
        default=None, description="Best (most negative) binding affinity in kcal/mol"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if docking failed"
    )
    engine: str = Field(
        default="vina",
        description=(
            "The docking engine that produced this result, 'unidock' or "
            "'vina'. Carried per result rather than left to /info so a stored "
            "pose records what actually ran, and so a caller comparing two "
            "scores can see whether they came from the same engine."
        ),
    )
    scoring_function: str = Field(
        default="vina",
        description="Scoring function used ('vina', 'vinardo', or 'ad4')",
    )
    seed: Optional[int] = Field(
        default=None,
        description="Random seed passed to docking/conformer generation (None when random)",
    )
    search_mode: Optional[str] = Field(
        default=None,
        description="Uni-Dock GPU search preset used ('fast', 'balance', 'detail'), or None on CPU",
    )
    effective_exhaustiveness: Optional[int] = Field(
        default=None,
        description="Effective exhaustiveness used on CPU Vina (None when Uni-Dock search_mode controlled effort)",
    )
    hydrated: bool = Field(
        default=False,
        description="Whether Forli & Olson AD4 hydrated docking (W.map) was used",
    )
    flex_residues: list[str] = Field(
        default_factory=list,
        description="Receptor side chains treated as flexible during docking",
    )
    docked_smiles: Optional[str] = Field(
        default=None,
        description="Canonical isomeric SMILES of the winning docked protonation/tautomer state",
    )
    formal_charge: Optional[int] = Field(
        default=None,
        description="Net formal charge of the winning docked microstate",
    )
    docking_mode: str = Field(
        default="flexible",
        description=(
            "Strategy used: 'flexible', 'rigid_ensemble', or -- when the input pose "
            "was preserved -- 'local' or 'score'"
        ),
    )
    conformers_generated: int = Field(
        default=0,
        description="Number of conformers generated (0 for flexible docking)",
    )
    best_conformer_idx: int = Field(
        default=0,
        description="Index of the best-scoring conformer in the ensemble",
    )
    rotatable_bonds: Optional[int] = Field(
        default=None,
        description="Number of rotatable bonds in the ligand",
    )


# =============================================================================
# Auto-Dock Models (combined preparation + docking)
# =============================================================================


class DockAutoRequest(BaseModel):
    """Request model for auto-routing docking pipeline.

    Accepts raw PDB **or** pre-prepared PDBQT for the receptor, plus raw
    SDF for the ligand.  The pipeline auto-detects PDBQT input and skips
    preparation when the receptor is already prepared, avoiding
    double-conversion and false size-limit rejections.
    """

    receptor_pdb: str = Field(
        ...,
        description=(
            "Receptor structure content in PDB or PDBQT format. "
            "If PDBQT is detected, preparation is skipped automatically."
        ),
    )
    ligand_sdf: str = Field(..., description="Raw SDF/MOL content for the ligand")

    center_x: float = Field(
        ..., description="X coordinate of search box center (Angstroms)"
    )
    center_y: float = Field(
        ..., description="Y coordinate of search box center (Angstroms)"
    )
    center_z: float = Field(
        ..., description="Z coordinate of search box center (Angstroms)"
    )

    size_x: float = Field(
        default=20.0,
        gt=0,
        le=30.0,
        description="Search box size in X dimension (Angstroms). "
        "Uni-Dock's GPU grid buffer holds 81 points per side at 0.375 A "
        "spacing, so 30 A is the ceiling; 30.5 A is refused by the device.",
    )
    size_y: float = Field(
        default=20.0,
        gt=0,
        le=30.0,
        description="Search box size in Y dimension (Angstroms). "
        "Uni-Dock's GPU grid buffer holds 81 points per side at 0.375 A "
        "spacing, so 30 A is the ceiling; 30.5 A is refused by the device.",
    )
    size_z: float = Field(
        default=20.0,
        gt=0,
        le=30.0,
        description="Search box size in Z dimension (Angstroms). "
        "Uni-Dock's GPU grid buffer holds 81 points per side at 0.375 A "
        "spacing, so 30 A is the ceiling; 30.5 A is refused by the device.",
    )

    exhaustiveness: int = Field(
        default=32,
        ge=1,
        le=64,
        description="Search thoroughness (higher = more accurate but slower)",
    )
    num_modes: int = Field(
        default=9,
        ge=1,
        le=20,
        description="Maximum number of binding poses to generate",
    )
    energy_range: float = Field(
        default=3.0,
        gt=0,
        description="Maximum energy difference from best pose (kcal/mol)",
    )
    num_conformers: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Number of conformers to generate for ensemble rigid docking",
    )
    rot_bond_threshold: int = Field(
        default=15,
        ge=0,
        le=100,
        description="Rotatable-bond count above which ensemble rigid docking is used",
    )
    score_mode: Literal["search", "local", "score"] = Field(
        default="search",
        description=(
            "What to do with the pose in the ligand SDF. 'search' ignores it and docks "
            "globally. 'local' minimises from it and keeps it. 'score' evaluates it "
            "untouched. The pose-preserving modes skip conformer generation entirely, "
            "since regenerating conformers would discard the pose being asked about."
        ),
    )
    remove_water: bool = Field(
        default=True,
        description=(
            "Strip waters during receptor preparation. The default is right "
            "for most receptors and wrong for pockets where water bridges the "
            "ligand to the protein: on CACHE #7's PGK2 controls, keeping the "
            "conserved waters moved redocking from 4.8 and 7.6 A to 1.8 and "
            "2.0. Pass False with a receptor already reduced to the waters "
            "worth keeping -- leaving all of them in fills the site."
        ),
    )
    remove_heteroatoms: bool = Field(
        default=True,
        description=(
            "Strip ligands, cofactors and ions during receptor preparation. "
            "Both of these are ignored when the receptor is supplied as PDBQT, "
            "which is used exactly as given."
        ),
    )
    pose_constraints: list[PoseConstraint] = Field(
        default_factory=list,
        description=(
            "Contacts a pose must make to count. Applied after docking, to "
            "pose selection rather than to the search."
        ),
    )
    constraint_mode: ConstraintMode = Field(
        default="rank",
        description=(
            "'rank' puts satisfying poses first, so pose 1 and best_affinity "
            "come from the best-scoring pose that makes the contact. "
            "'report' only annotates. Ignored when no constraints are given."
        ),
    )
    ph: float = Field(
        default=7.4,
        ge=0.0,
        le=14.0,
        description="Physiological pH for ligand protonation state preparation",
    )
    ionize: bool = Field(
        default=True,
        description=(
            "Apply pH-dependent protonation and canonical tautomer preparation via "
            "dimorphite_dl during search docking. Ignored in pose-preserving modes "
            "('local', 'score')."
        ),
    )
    enumerate_states: bool = Field(
        default=False,
        description="Dock multiple protonation/tautomer microstates within pH +/- 0.5 and keep the best",
    )
    max_states: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Maximum number of protonation/tautomer microstates when enumerate_states=True",
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Deterministic random seed for conformer embedding and docking (0 = random)",
    )
    scoring: ScoringFunction = Field(
        default="vina",
        description="Scoring function ('vina', 'vinardo', or 'ad4'). Automatically promoted to 'ad4' when hydrate=True.",
    )
    hydrate: bool = Field(
        default=False,
        description="Enable Forli & Olson AD4 hydrated docking (Meeko hydrate=True + W.map; implies scoring='ad4')",
    )
    flex_residues: list[str] = Field(
        default_factory=list,
        description="Receptor side chains to treat as flexible via Meeko Polymer + --flex (e.g. ['A:242'])",
    )
    search_mode: Optional[SearchMode] = Field(
        default=None,
        description="Uni-Dock GPU search preset ('fast', 'balance', 'detail')",
    )
    search_preset: Optional[SearchMode] = Field(
        default=None,
        description="Alias for search_mode (accepted for benchmark compatibility)",
    )


# =============================================================================
# Probe Grid Models
# =============================================================================


class ProbeGridRequest(BaseModel):
    """Request model for probe interaction-energy grids."""

    pdb_content: str = Field(
        ..., description="PDB format string of the receptor protein"
    )
    center: list[float] = Field(
        ..., min_length=3, max_length=3, description="Box centre [x, y, z] in angstrom"
    )
    size: list[float] = Field(
        default=[20.0, 20.0, 20.0],
        min_length=3,
        max_length=3,
        description="Box dimensions [x, y, z] in angstrom",
    )
    spacing: float = Field(
        default=0.5,
        ge=0.2,
        le=1.0,
        description="Grid spacing in angstrom. 0.5 matches AutoDock's default.",
    )
    probes: list[str] = Field(
        default=list(DEFAULT_PROBES),
        min_length=1,
        description=(
            "Probe atom types, named for Vina's XS types: C_H hydrophobic carbon, "
            "C_P polar carbon, N_P/N_A/N_D nitrogen, O_A/O_DA oxygen."
        ),
    )
    atom_typing: Literal["template", "pdbqt"] = Field(
        default="template",
        description=(
            "'template' types the 20 standard amino acids from known chemistry "
            "and falls back to the PDBQT for everything else. 'pdbqt' uses "
            "OpenBabel's perception throughout, reproducing Vina's own typing."
        ),
    )
    max_minima: int = Field(
        default=5, ge=1, le=50, description="Ranked minima to return per probe"
    )
    min_separation: float = Field(
        default=2.0,
        gt=0.0,
        description="Minimum distance in angstrom between two reported minima",
    )
    remove_water: bool = Field(
        default=True, description="Remove water molecules before typing"
    )
    remove_heteroatoms: bool = Field(
        default=False,
        description="Remove ligands and cofactors. Keep False to include cofactors.",
    )
    ph: float = Field(
        default=7.4,
        ge=0.0,
        le=14.0,
        description="pH for protonation state determination",
    )


class ProbeGridMinimum(BaseModel):
    """One ranked interaction hotspot."""

    probe: str = Field(..., description="Probe type that found this minimum")
    family: str = Field(
        ...,
        description=(
            "Pharmacophore family of the ligand atom belonging here. An acceptor "
            "probe sits next to a receptor donor, so its minima are Acceptor sites."
        ),
    )
    x: float
    y: float
    z: float
    energy: float = Field(..., description="Vina interaction energy in kcal/mol")


class ProbeGridResponse(BaseModel):
    """Response model for probe interaction-energy grids."""

    success: bool
    npz_base64: Optional[str] = Field(
        default=None,
        description=(
            "Base64 of a compressed .npz holding one array under the key 'data', "
            "shaped (n_probes, nx, ny, nz) in the order given by 'probes'."
        ),
    )
    probes: Optional[list[str]] = Field(default=None)
    origin: Optional[list[float]] = Field(
        default=None,
        description="Coordinate of grid index (0, 0, 0); point (i, j, k) is origin + spacing * (i, j, k)",
    )
    spacing: Optional[float] = Field(default=None)
    shape: Optional[list[int]] = Field(default=None, description="(nx, ny, nz)")
    minima: Optional[list[ProbeGridMinimum]] = Field(
        default=None, description="Ranked hotspots, most negative energy first"
    )
    num_receptor_atoms: Optional[int] = Field(
        default=None, description="Heavy atoms within reach of the box"
    )
    num_template_typed: Optional[int] = Field(
        default=None,
        description="How many of those were typed from residue templates rather than perceived",
    )
    error: Optional[str] = Field(default=None)


# =============================================================================
# Info/Health Models
# =============================================================================


class VinaInfoResponse(BaseModel):
    """Response model for service info."""

    vina_version: str = Field(..., description="Autodock Vina / Uni-Dock version")
    gpu_available: bool = Field(
        ..., description="Whether GPU docking will work (nvidia-smi detects GPU)"
    )
    gpu_enabled: bool = Field(
        ...,
        description=(
            "Whether the resolved docking engine is Uni-Dock, set by "
            "AEVOM_DOCKING_ENGINE=unidock (or the deprecated VINA_GPU=true)"
        ),
    )
    gpu_backend: str = Field(
        default="none",
        description="GPU docking backend: 'unidock' if GPU enabled and available, 'cpu_vina' if CPU-only, 'none' if GPU enabled but unavailable",
    )
    engine: str = Field(
        default="vina",
        description="The docking engine actually in use: 'unidock' or 'vina'",
    )
    engine_downgraded: bool = Field(
        default=False,
        description=(
            "True when CPU Vina is running because the requested engine was "
            "unavailable rather than because it was asked for. Readable here "
            "so a caller can tell the two apart without container log access."
        ),
    )
    engine_notices: list[str] = Field(
        default_factory=list,
        description="Why the engine differs from the one requested, if it does",
    )


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str = Field(default="healthy")
    service: str = Field(default="vina")


class LibraryLigand(BaseModel):
    """One compound of a library, named so its result can be found again."""

    name: str = Field(..., min_length=1, max_length=128,
                      description="Identifier, unique within the request")
    sdf: Optional[str] = Field(
        default=None, description="Raw SDF/MOL content, with a 3D conformer"
    )
    smiles: Optional[str] = Field(
        default=None,
        description="SMILES string (alternative to sdf; embedded deterministically via ETKDGv3)",
    )

    @model_validator(mode="after")
    def _require_sdf_or_smiles(self) -> "LibraryLigand":
        if not (self.sdf and self.sdf.strip()) and not (self.smiles and self.smiles.strip()):
            raise ValueError("Each library ligand must provide either 'sdf' or 'smiles'")
        return self


class DockLibraryRequest(BaseModel):
    """Dock many different ligands into one receptor in one engine call.

    The batch form of :class:`DockAutoRequest`. The receptor is prepared once
    and every ligand goes into a single Uni-Dock ``--gpu_batch``, which is what
    the GPU path is for: submitted one at a time, each ligand pays full
    receptor setup and GPU context cost.
    """

    receptor_pdb: str = Field(
        ..., description="Receptor as PDB, or pre-prepared PDBQT"
    )
    ligands: list[LibraryLigand] = Field(
        ..., min_length=1, max_length=500,
        description="The library; names must be unique within the request",
    )
    center_x: float = Field(..., description="Search box centre x")
    center_y: float = Field(..., description="Search box centre y")
    center_z: float = Field(..., description="Search box centre z")
    size_x: float = Field(default=22.0, gt=0, le=30.0, description="Box size x; the GPU grid buffer caps a side at 30 A")
    size_y: float = Field(default=22.0, gt=0, le=30.0, description="Box size y; the GPU grid buffer caps a side at 30 A")
    size_z: float = Field(default=22.0, gt=0, le=30.0, description="Box size z; the GPU grid buffer caps a side at 30 A")
    exhaustiveness: int = Field(default=32, ge=1, le=64, description="Search effort")
    num_modes: int = Field(default=1, ge=1, le=20, description="Poses kept per ligand")
    energy_range: float = Field(default=3.0, gt=0, le=10.0)
    remove_water: bool = Field(
        default=False,
        description=(
            "Strip every water before docking. False by default here, unlike "
            "the single-ligand endpoint: a library is usually screened against "
            "a receptor whose waters were chosen deliberately"
        ),
    )
    remove_heteroatoms: bool = Field(default=True)
    ph: float = Field(default=7.4, ge=0.0, le=14.0)
    ionize: bool = Field(
        default=True,
        description="Apply pH-dependent protonation/tautomer prep via dimorphite_dl",
    )
    enumerate_states: bool = Field(default=False)
    max_states: int = Field(default=4, ge=1, le=16)
    seed: int = Field(default=42, ge=0)
    scoring: ScoringFunction = Field(default="vina")
    hydrate: bool = Field(default=False)
    flex_residues: list[str] = Field(default_factory=list)
    search_mode: Optional[SearchMode] = Field(default=None)
    search_preset: Optional[SearchMode] = Field(default=None)
    timeout_s: int = Field(
        default=3600, ge=60, le=14400,
        description="Wall-clock limit for one engine invocation",
    )


class LibraryResult(BaseModel):
    """One ligand's outcome."""

    name: str
    poses: list[DockingPose] = Field(default_factory=list)
    best_affinity: Optional[float] = None
    rotatable_bonds: Optional[int] = None
    docked_smiles: Optional[str] = None
    formal_charge: Optional[int] = None


class LibraryFailure(BaseModel):
    name: str
    error: str


class DockLibraryResponse(BaseModel):
    """Results for a library, successes and failures both named.

    A ligand that failed is in ``errors`` rather than absent from ``results``:
    a silent gap is indistinguishable from a compound that was never sent.
    """

    success: bool
    results: list[LibraryResult] = Field(default_factory=list)
    errors: list[LibraryFailure] = Field(default_factory=list)
    docked: int = 0
    requested: int = 0
    engine: Optional[str] = None
    scoring_function: str = "vina"
    seed: Optional[int] = None
    search_mode: Optional[str] = None
    effective_exhaustiveness: Optional[int] = None
    hydrated: bool = False
    flex_residues: list[str] = Field(default_factory=list)
    gpu_accelerated: bool = False
    execution_time_ms: int = 0
    docking_mode: Optional[str] = None
    error: Optional[str] = None
