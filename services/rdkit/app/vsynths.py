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

"""Open Apache-2.0 RDKit V-SYNTHES hierarchical synthon screening engine.

Pure CPU (RDKit + NumPy). Zero Enamine products, zero PyTorch.

Implements the 3-stage hierarchical structure-based screening workflow:
  Stage 1 (`prepare_mels`): Cap open building blocks (CC BY 4.0 NCI SAVI-2020 /
      ZINC BB-Now / built-in open med-chem seed set / user SDFs) at their reactive
      handle with a minimal methyl cap to form Minimal Enumeration Library (MEL)
      fragments, tagging exact anchor/cap atom indices.
  Stage 2 (`triage_mel_poses`): Evaluate docked 3D MEL poses inside the receptor
      pocket using `fragment_link.free_depth` (45 deg cone ray-march) and
      `fragment_link.burial`, retaining only synthons whose growth vector points
      into unoccupied, buried pocket space.
  Stage 3 (`enumerate_products`): Enumerate focused 2-component SMIRKS coupling
      products from surviving Stage 2 synthons x partner building blocks,
      deduplicating and filtering with `gates.evaluate` (`forbidden_smarts`,
      `required_smarts`, QED/MW/LogP/PAINS/Brenk).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from . import fragment_link as fl
from . import gates as mol_gates
from .chemspace_local import is_excluded_catalog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenReaction:
    id: str
    name: str
    smirks: str
    role_a: str
    role_b: str
    smarts_a: str
    smarts_b: str
    cap_smirks_a: str  # caps role_a reactive handle with methyl (or methyl-amide/amine)
    cap_smirks_b: str  # caps role_b reactive handle with methyl/acetyl


OPEN_REACTIONS: dict[str, OpenReaction] = {
    "amide_coupling": OpenReaction(
        id="amide_coupling",
        name="Amide coupling (carboxylic acid + amine)",
        smirks="[C:1](=[O:2])[OH].[N;H2,H1;!$(NC=O);!$(NS=O):3]>>[C:1](=[O:2])[N:3]",
        role_a="carboxylic_acid",
        role_b="amine",
        smarts_a="[CX3](=O)[OX2H1]",
        smarts_b="[NX3;H2,H1;!$(NC=O);!$(NS=O)]",
        cap_smirks_a="[C:1](=[O:2])[OH]>>[C:1](=[O:2])N[CH3]",
        cap_smirks_b="[N;H2,H1;!$(NC=O);!$(NS=O):1]>>[N:1]C(=O)[CH3]",
    ),
    "sulfonamide_coupling": OpenReaction(
        id="sulfonamide_coupling",
        name="Sulfonamide coupling (sulfonyl chloride + amine)",
        smirks="[S:1](=[O:2])(=[O:3])Cl.[N;H2,H1;!$(NC=O);!$(NS=O):4]>>[S:1](=[O:2])(=[O:3])[N:4]",
        role_a="sulfonyl_chloride",
        role_b="amine",
        smarts_a="[SX4](=O)(=O)Cl",
        smarts_b="[NX3;H2,H1;!$(NC=O);!$(NS=O)]",
        cap_smirks_a="[S:1](=[O:2])(=[O:3])Cl>>[S:1](=[O:2])(=[O:3])N[CH3]",
        cap_smirks_b="[N;H2,H1;!$(NC=O);!$(NS=O):1]>>[N:1]S(=O)(=O)[CH3]",
    ),
    "suzuki_coupling": OpenReaction(
        id="suzuki_coupling",
        name="Suzuki-Miyaura cross-coupling (aryl halide + aryl boronic acid)",
        smirks="[c:1][Br,I].[c:2]B(O)O>>[c:1][c:2]",
        role_a="aryl_halide",
        role_b="aryl_boronic_acid",
        smarts_a="[c][Br,I]",
        smarts_b="[c]B([OH])[OH]",
        cap_smirks_a="[c:1][Br,I]>>[c:1][CH3]",
        cap_smirks_b="[c:1]B(O)O>>[c:1][CH3]",
    ),
    "reductive_amination": OpenReaction(
        id="reductive_amination",
        name="Reductive amination (aldehyde + amine)",
        smirks="[CH1:1]=[O].[N;H2,H1;!$(NC=O);!$(NS=O):2]>>[CH2:1][N:2]",
        role_a="aldehyde",
        role_b="amine",
        smarts_a="[CX3H1](=O)[#6]",
        smarts_b="[NX3;H2,H1;!$(NC=O);!$(NS=O)]",
        cap_smirks_a="[CH1:1]=[O]>>[CH2:1]N[CH3]",
        cap_smirks_b="[N;H2,H1;!$(NC=O);!$(NS=O):1]>>[N:1][CH3]",
    ),
    "snar_heteroaryl": OpenReaction(
        id="snar_heteroaryl",
        name="SNAr nucleophilic aromatic substitution (chloropyrimidine/pyridine + amine)",
        smirks="[c;r6;$(c(n)Cl),$(c(n)F):1]([Cl,F]).[N;H2,H1;!$(NC=O);!$(NS=O):2]>>[c:1][N:2]",
        role_a="heteroaryl_halide",
        role_b="amine",
        smarts_a="[c;r6;$(c(n)Cl),$(c(n)F)][Cl,F]",
        smarts_b="[NX3;H2,H1;!$(NC=O);!$(NS=O)]",
        cap_smirks_a="[c;r6;$(c(n)Cl),$(c(n)F):1]([Cl,F])>>[c:1]N[CH3]",
        cap_smirks_b="[N;H2,H1;!$(NC=O);!$(NS=O):1]>>[N:1]c1ncccn1",
    ),
    "urea_formation": OpenReaction(
        id="urea_formation",
        name="Urea coupling (isocyanate + amine)",
        smirks="[N:1]=C=[O:2].[N;H2,H1;!$(NC=O);!$(NS=O):3]>>[N:1]C(=[O:2])[N:3]",
        role_a="isocyanate",
        role_b="amine",
        smarts_a="[NX2]=C=O",
        smarts_b="[NX3;H2,H1;!$(NC=O);!$(NS=O)]",
        cap_smirks_a="[N:1]=C=[O:2]>>[N:1]C(=[O:2])N[CH3]",
        cap_smirks_b="[N;H2,H1;!$(NC=O);!$(NS=O):1]>>[N:1]C(=O)N[CH3]",
    ),
}

# Built-in CC0 / open med-chem seed building-block set (zero Enamine entries) so
# V-SYNTHES works out-of-the-box even when no external SAVI/ZINC BB-Now catalog is mounted.
BUILTIN_OPEN_BUILDING_BLOCKS: list[dict[str, str]] = [
    # Carboxylic acids (role_a for amide_coupling)
    {"id": "OPEN_ACID_01", "smiles": "O=C(O)c1ccccc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ACID_02", "smiles": "O=C(O)c1ccc(F)cc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ACID_03", "smiles": "O=C(O)c1ccncc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ACID_04", "smiles": "O=C(O)c1ccc2[nH]ccc2c1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ACID_05", "smiles": "O=C(O)c1cc(Cl)ccc1O", "catalog": "open_savi_seed"},
    {"id": "OPEN_ACID_06", "smiles": "O=C(O)CC1CCCCC1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ACID_07", "smiles": "O=C(O)c1cnc2ccccc2c1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ACID_08", "smiles": "O=C(O)c1cc2ccccc2[nH]1", "catalog": "open_savi_seed"},
    # Amines (role_b for amide, sulfonamide, reductive amination, SNAr, urea)
    {"id": "OPEN_AMINE_01", "smiles": "Nc1ccc(F)cc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_AMINE_02", "smiles": "Nc1ccncc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_AMINE_03", "smiles": "NCc1ccccc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_AMINE_04", "smiles": "C1CCNCC1", "catalog": "open_savi_seed"},
    {"id": "OPEN_AMINE_05", "smiles": "C1COCCN1", "catalog": "open_savi_seed"},
    {"id": "OPEN_AMINE_06", "smiles": "Nc1ccc(C(F)(F)F)cc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_AMINE_07", "smiles": "NC1CCC1", "catalog": "open_savi_seed"},
    {"id": "OPEN_AMINE_08", "smiles": "Nc1cnc(C)cn1", "catalog": "open_savi_seed"},
    # Sulfonyl chlorides
    {"id": "OPEN_SULF_01", "smiles": "O=S(=O)(Cl)c1ccccc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_SULF_02", "smiles": "O=S(=O)(Cl)c1ccc(F)cc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_SULF_03", "smiles": "O=S(=O)(Cl)c1cccs1", "catalog": "open_savi_seed"},
    # Aryl halides & boronic acids (Suzuki)
    {"id": "OPEN_ARBR_01", "smiles": "Brc1ccc2[nH]ncc2c1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ARBR_02", "smiles": "Brc1cnc2ccccc2c1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ARBR_03", "smiles": "Brc1ccc(OC)cc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_BOR_01", "smiles": "OB(O)c1ccc(F)cc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_BOR_02", "smiles": "OB(O)c1ccncc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_BOR_03", "smiles": "OB(O)c1ccc(C#N)cc1", "catalog": "open_savi_seed"},
    # Aldehydes
    {"id": "OPEN_ALD_01", "smiles": "O=Cc1ccc(F)cc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ALD_02", "smiles": "O=Cc1ccncc1", "catalog": "open_savi_seed"},
    # Heteroaryl halides (SNAr)
    {"id": "OPEN_SNAR_01", "smiles": "Clc1ncnc2[nH]ccc12", "catalog": "open_savi_seed"},
    {"id": "OPEN_SNAR_02", "smiles": "Clc1ncc(F)cn1", "catalog": "open_savi_seed"},
    # Isocyanates (urea_formation)
    {"id": "OPEN_ISO_01", "smiles": "O=C=Nc1ccccc1", "catalog": "open_savi_seed"},
    {"id": "OPEN_ISO_02", "smiles": "O=C=Nc1ccc(F)cc1", "catalog": "open_savi_seed"},
]


def list_open_reactions() -> list[dict[str, str]]:
    return [
        {"id": r.id, "name": r.name, "role_a": r.role_a, "role_b": r.role_b, "smirks": r.smirks}
        for r in OPEN_REACTIONS.values()
    ]


def _load_mounted_catalog(catalog_dir: Optional[str] = None, max_blocks: int = 2000) -> list[dict[str, str]]:
    """Load optional mounted open building blocks (SAVI-2020 CC BY 4.0 / ZINC BB-Now .smi) if present."""
    root = Path(catalog_dir or os.environ.get("SYNTHON_CATALOG_DIR", "/data/synthons"))
    if not root.exists():
        return []
    blocks: list[dict[str, str]] = []
    for path in sorted(root.glob("*.smi")):
        if is_excluded_catalog(path.name):
            continue
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                cat = parts[2] if len(parts) > 2 else path.stem
                if is_excluded_catalog(cat):
                    continue
                blocks.append({"id": parts[1] if len(parts) > 1 else f"{path.stem}_{idx+1}", "smiles": parts[0], "catalog": cat})
                if len(blocks) >= max_blocks:
                    return blocks
    return blocks


def _resolve_building_blocks(user_blocks: Optional[list[dict[str, Any]]], catalog_dir: Optional[str] = None) -> list[dict[str, str]]:
    if user_blocks is not None:
        clean: list[dict[str, str]] = []
        for idx, b in enumerate(user_blocks):
            cat = str(b.get("catalog") or "user_open")
            if is_excluded_catalog(cat) or is_excluded_catalog(str(b.get("id") or "")):
                continue
            smi = (b.get("smiles") or "").strip()
            if smi:
                clean.append({"id": str(b.get("id") or f"BB_{idx+1}"), "smiles": smi, "catalog": cat})
        if not clean:
            raise ValueError(
                "No usable non-excluded building blocks remained in the supplied user building_blocks list "
                "(Enamine / REAL catalogs are excluded)."
            )
        return clean
    mounted = _load_mounted_catalog(catalog_dir)
    return mounted if mounted else list(BUILTIN_OPEN_BUILDING_BLOCKS)


def _locate_cap_vector_on_pose(
    mol: Chem.Mol,
    reaction_id: Optional[str],
    role: Optional[str],
    pos: np.ndarray,
    protein: np.ndarray,
) -> Optional[tuple[int, int]]:
    """Locate the (anchor_idx, cap_idx) bond on a docked 3D MEL pose using reaction cap chemistry.

    Atom indices change after canonical SMILES -> ETKDG -> Vina -> SDF round-trips, so we match
    the introduced cap substructure directly on the 3D docked molecule rather than trusting
    pre-canonicalization indices.
    """
    cap_smarts_by_rxn_role: dict[tuple[str, str], str] = {
        ("amide_coupling", "A"): "[CX3](=O)[NX3H1][CH3]",       # N -> CH3
        ("amide_coupling", "B"): "[NX3][CX3](=O)[CH3]",         # C(=O) -> CH3
        ("sulfonamide_coupling", "A"): "[SX4](=O)(=O)[NX3H1][CH3]",
        ("sulfonamide_coupling", "B"): "[NX3][SX4](=O)(=O)[CH3]",
        ("reductive_amination", "A"): "[CX4H2][NX3H1][CH3]",
        ("reductive_amination", "B"): "[NX3][CH3]",
        ("snar_heteroaryl", "A"): "[c;r6][NX3H1][CH3]",
        ("urea_formation", "A"): "[NX3]C(=O)[NX3H1][CH3]",
        ("urea_formation", "B"): "[NX3]C(=O)[NX3H1][CH3]",
    }
    candidates: list[tuple[int, int]] = []
    smarts = cap_smarts_by_rxn_role.get(((reaction_id or ""), (role or "").upper()))
    if smarts:
        pat = Chem.MolFromSmarts(smarts)
        if pat is not None:
            for match in mol.GetSubstructMatches(pat):
                # Last atom in each SMARTS pattern above is the terminal [CH3] cap carbon; penultimate is anchor
                cap_i = match[-1]
                anc_i = match[-2]
                if mol.GetBondBetweenAtoms(anc_i, cap_i) is not None:
                    candidates.append((anc_i, cap_i))

    if not candidates:
        candidates = [
            (atom.GetNeighbors()[0].GetIdx(), atom.GetIdx())
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 6 and atom.GetDegree() == 1 and atom.GetNeighbors()
        ]
    if not candidates:
        candidates = [
            (atom.GetNeighbors()[0].GetIdx(), atom.GetIdx())
            for atom in mol.GetAtoms()
            if atom.GetDegree() == 1 and atom.GetNeighbors()
        ]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return max(
        candidates,
        key=lambda pair: fl.free_depth(pos[pair[0]], pos[pair[1]] - pos[pair[0]], protein),
    )


def _cap_synthon(mol: Chem.Mol, cap_rxn: AllChem.ChemicalReaction) -> Optional[tuple[Chem.Mol, int, int]]:
    """Apply minimal capping reaction and identify (capped_mol, anchor_atom_idx, cap_carbon_idx)."""
    prods = cap_rxn.RunReactants((mol,))
    if not prods:
        return None
    cand = prods[0][0]
    try:
        Chem.SanitizeMol(cand)
    except Exception:
        return None

    # Locate the newly introduced terminal methyl cap carbon (not present in original atom count or tagged)
    orig_n = mol.GetNumAtoms()
    cap_idx = -1
    anchor_idx = -1
    for atom in cand.GetAtoms():
        if atom.GetAtomicNum() == 6 and atom.GetDegree() == 1 and atom.GetTotalNumHs() == 3:
            nbrs = atom.GetNeighbors()
            if nbrs:
                cap_idx = atom.GetIdx()
                anchor_idx = nbrs[0].GetIdx()
                if atom.GetIdx() >= orig_n - 2:
                    break
    if cap_idx < 0:
        # Fallback: last heavy atom + its neighbor
        cap_idx = cand.GetNumAtoms() - 1
        nbrs = cand.GetAtomWithIdx(cap_idx).GetNeighbors()
        anchor_idx = nbrs[0].GetIdx() if nbrs else 0
    return cand, anchor_idx, cap_idx


def prepare_mels(
    reaction_ids: Optional[list[str]] = None,
    building_blocks: Optional[list[dict[str, Any]]] = None,
    max_mels: int = 200,
    catalog_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Stage 1: Cap compatible building blocks into Minimal Enumeration Library (MEL) fragments."""
    rxn_names = reaction_ids or ["amide_coupling", "sulfonamide_coupling", "suzuki_coupling"]
    selected_rxns = [OPEN_REACTIONS[r] for r in rxn_names if r in OPEN_REACTIONS]
    if not selected_rxns:
        raise ValueError(f"No valid open reactions selected. Available: {sorted(OPEN_REACTIONS)}")

    blocks = _resolve_building_blocks(building_blocks, catalog_dir)
    parsed_blocks: list[tuple[dict[str, str], Chem.Mol]] = []
    for b in blocks:
        m = Chem.MolFromSmiles(b["smiles"])
        if m is not None:
            parsed_blocks.append((b, m))

    mels: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    partner_counts: dict[str, dict[str, int]] = {}

    for rxn in selected_rxns:
        pat_a = Chem.MolFromSmarts(rxn.smarts_a)
        pat_b = Chem.MolFromSmarts(rxn.smarts_b)
        cap_a = AllChem.ReactionFromSmarts(rxn.cap_smirks_a)
        cap_b = AllChem.ReactionFromSmarts(rxn.cap_smirks_b)

        a_blocks = [(b, m) for b, m in parsed_blocks if m.HasSubstructMatch(pat_a)]
        b_blocks = [(b, m) for b, m in parsed_blocks if m.HasSubstructMatch(pat_b)]
        partner_counts[rxn.id] = {rxn.role_a: len(a_blocks), rxn.role_b: len(b_blocks)}
        if not a_blocks or not b_blocks:
            continue

        # Create MELs from role_a synthons (to be expanded by role_b partners in Stage 3)
        for b, m in a_blocks:
            capped = _cap_synthon(m, cap_a)
            if capped is None:
                continue
            cmol, anchor_idx, cap_idx = capped
            csmi = Chem.MolToSmiles(cmol, canonical=True)
            key = (rxn.id, "A", csmi)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            mels.append(
                {
                    "mel_id": f"MEL_{rxn.id}_A_{b['id']}",
                    "reaction_id": rxn.id,
                    "role": "A",
                    "synthon_id": b["id"],
                    "synthon_smiles": Chem.MolToSmiles(m, canonical=True),
                    "mel_smiles": csmi,
                    "catalog": b["catalog"],
                    "anchor_atom_idx": int(anchor_idx),
                    "cap_atom_idx": int(cap_idx),
                    "partner_pool_size": len(b_blocks),
                }
            )
            if len(mels) >= max_mels:
                break

        # Also create MELs from role_b synthons (to be expanded by role_a partners)
        if len(mels) < max_mels:
            for b, m in b_blocks:
                capped = _cap_synthon(m, cap_b)
                if capped is None:
                    continue
                cmol, anchor_idx, cap_idx = capped
                csmi = Chem.MolToSmiles(cmol, canonical=True)
                key = (rxn.id, "B", csmi)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                mels.append(
                    {
                        "mel_id": f"MEL_{rxn.id}_B_{b['id']}",
                        "reaction_id": rxn.id,
                        "role": "B",
                        "synthon_id": b["id"],
                        "synthon_smiles": Chem.MolToSmiles(m, canonical=True),
                        "mel_smiles": csmi,
                        "catalog": b["catalog"],
                        "anchor_atom_idx": int(anchor_idx),
                        "cap_atom_idx": int(cap_idx),
                        "partner_pool_size": len(a_blocks),
                    }
                )
                if len(mels) >= max_mels:
                    break

    return {
        "success": True,
        "num_mels": len(mels),
        "reactions": [r.id for r in selected_rxns],
        "partner_counts": partner_counts,
        "virtual_space_size": sum(
            c[OPEN_REACTIONS[rid].role_a] * c[OPEN_REACTIONS[rid].role_b]
            for rid, c in partner_counts.items()
        ),
        "mels": mels,
    }


def _receptor_heavy_coords(receptor_pdb: str) -> np.ndarray:
    coords: list[list[float]] = []
    for line in receptor_pdb.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        elem = line[76:78].strip().upper() if len(line) >= 78 else ""
        aname = line[12:16].strip().upper()
        if elem == "H" or (not elem and aname.startswith("H")):
            continue
        try:
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except ValueError:
            continue
    return np.asarray(coords, dtype=np.float64) if coords else np.zeros((0, 3), dtype=np.float64)


def triage_mel_poses(
    receptor_pdb: str,
    poses: list[dict[str, Any]],
    min_free_depth_a: float = 3.5,
    min_burial: float = 0.15,
    top_k: int = 15,
) -> dict[str, Any]:
    """Stage 2: Triage docked MEL poses using fragment_link 45-deg cone free_depth and burial."""
    protein = _receptor_heavy_coords(receptor_pdb)
    scored: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for p in poses:
        mel_id = str(p.get("mel_id") or p.get("id") or "MEL")
        sdf = p.get("sdf") or ""
        score = float(p.get("score") if p.get("score") is not None else p.get("affinity_kcal_mol", 0.0))
        mol = Chem.MolFromMolBlock(sdf, removeHs=True, sanitize=True) if sdf else None
        if mol is None or mol.GetNumConformers() == 0:
            rejected.append({"mel_id": mel_id, "reason": "invalid_3d_pose"})
            continue

        conf = mol.GetConformer()
        pos = conf.GetPositions()

        pair = _locate_cap_vector_on_pose(
            mol,
            p.get("reaction_id"),
            p.get("role"),
            pos,
            protein,
        )
        if pair is None:
            rejected.append({"mel_id": mel_id, "reason": "no_growth_vector"})
            continue
        a_idx, c_idx = pair

        anchor = pos[a_idx]
        direction = pos[c_idx] - anchor
        norm = float(np.linalg.norm(direction))
        if norm < 1e-4:
            rejected.append({"mel_id": mel_id, "reason": "degenerate_vector"})
            continue
        direction = direction / norm

        depth = float(fl.free_depth(anchor, direction, protein))
        bur = fl.burial(anchor, direction, protein)
        bur_val = float(bur) if bur is not None else 0.5

        if depth < min_free_depth_a:
            rejected.append({"mel_id": mel_id, "reason": f"blocked_vector (free_depth={depth:.2f} A < {min_free_depth_a})"})
            continue
        if len(protein) > 0 and bur_val < min_burial:
            rejected.append({"mel_id": mel_id, "reason": f"solvent_exposed (burial={bur_val:.2f} < {min_burial})"})
            continue

        # Combined triage score: rewards stronger binding (-score for kcal/mol) + enclosed growth room
        triage_score = (-score) + 0.35 * min(depth, 10.0) + 1.5 * bur_val
        scored.append(
            {
                "mel_id": mel_id,
                "reaction_id": p.get("reaction_id"),
                "role": p.get("role"),
                "synthon_id": p.get("synthon_id"),
                "synthon_smiles": p.get("synthon_smiles"),
                "docking_score": round(score, 3),
                "free_depth_a": round(depth, 2),
                "burial": round(bur_val, 3),
                "triage_score": round(triage_score, 3),
            }
        )

    scored.sort(key=lambda r: r["triage_score"], reverse=True)
    return {
        "success": True,
        "num_input": len(poses),
        "num_passed": len(scored),
        "num_rejected": len(rejected),
        "selected_mels": scored[: int(top_k)],
        "rejected": rejected[:50],
    }


def enumerate_products(
    selected_mels: list[dict[str, Any]],
    building_blocks: Optional[list[dict[str, Any]]] = None,
    max_products: int = 200,
    forbidden_smarts: Optional[list[Any]] = None,
    required_smarts: Optional[list[Any]] = None,
    gate_thresholds: Optional[dict[str, Any]] = None,
    catalog_dir: Optional[str] = None,
) -> dict[str, Any]:
    """Stage 3: Enumerate 2-component SMIRKS products from Stage 2 MELs and apply molecule_gates + forbidden_smarts."""
    blocks = _resolve_building_blocks(building_blocks, catalog_dir)
    parsed_blocks: list[tuple[dict[str, str], Chem.Mol]] = []
    for b in blocks:
        m = Chem.MolFromSmiles(b["smiles"])
        if m is not None:
            parsed_blocks.append((b, m))

    raw_products: list[dict[str, Any]] = []
    seen_smiles: set[str] = set()
    # Distribute enumeration quota fairly across surviving Stage-2 MELs
    total_cap = max_products * 2
    per_mel_quota = max(2, (total_cap + max(1, len(selected_mels)) - 1) // max(1, len(selected_mels)))

    for mel in selected_mels:
        rxn_id = mel.get("reaction_id")
        role = (mel.get("role") or "A").upper()
        syn_smi = mel.get("synthon_smiles") or ""
        if rxn_id not in OPEN_REACTIONS or not syn_smi:
            continue
        rxn_def = OPEN_REACTIONS[rxn_id]
        syn_mol = Chem.MolFromSmiles(syn_smi)
        if syn_mol is None:
            continue

        rxn = AllChem.ReactionFromSmarts(rxn_def.smirks)
        partner_pat = Chem.MolFromSmarts(rxn_def.smarts_b if role == "A" else rxn_def.smarts_a)
        mel_added = 0

        for b, pmol in parsed_blocks:
            if not pmol.HasSubstructMatch(partner_pat):
                continue
            reactants = (syn_mol, pmol) if role == "A" else (pmol, syn_mol)
            try:
                out_sets = rxn.RunReactants(reactants)
            except Exception:
                continue
            for pset in out_sets:
                prod = pset[0]
                try:
                    Chem.SanitizeMol(prod)
                    can = Chem.MolToSmiles(prod, canonical=True)
                except Exception:
                    continue
                if can in seen_smiles:
                    continue
                seen_smiles.add(can)
                raw_products.append(
                    {
                        "id": f"VS_{rxn_id}_{mel.get('synthon_id', 'S')}_{b['id']}",
                        "smiles": can,
                        "reaction_id": rxn_id,
                        "parent_mel_id": mel.get("mel_id"),
                        "synthon_a": mel.get("synthon_id") if role == "A" else b["id"],
                        "synthon_b": b["id"] if role == "A" else mel.get("synthon_id"),
                        "catalog": b["catalog"],
                    }
                )
                mel_added += 1
                break  # one regioisomer per partner pair to maintain diversity
            if mel_added >= per_mel_quota or len(raw_products) >= total_cap:
                break
        if len(raw_products) >= total_cap:
            break

    if not raw_products:
        return {
            "success": True,
            "num_enumerated": 0,
            "num_passed_gates": 0,
            "products": [],
            "filtered_out": 0,
        }

    # Filter enumerated products through Aevom's molecule_gates in chunks <= 256 (gates.MAX_MOLECULES)
    gate_results: list[Any] = []
    for start in range(0, len(raw_products), 256):
        chunk = raw_products[start : start + 256]
        report, err = mol_gates.evaluate(
            smiles_list=[p["smiles"] for p in chunk],
            thresholds=gate_thresholds,
            forbidden_smarts=forbidden_smarts,
            required_smarts=required_smarts,
        )
        if err or report is None:
            raise ValueError(f"Gate evaluation failed during V-SYNTHES enumeration: {err}")
        gate_results.extend(report.results)

    passed: list[dict[str, Any]] = []
    filtered_out = 0
    for prod, mol_res in zip(raw_products, gate_results):
        is_passed = mol_res["passed"] if isinstance(mol_res, dict) else mol_res.passed
        props = (mol_res.get("properties") or {}) if isinstance(mol_res, dict) else (mol_res.properties or {})
        if is_passed:
            passed.append(
                {
                    **prod,
                    "mw": round(float(props.get("mw", 0.0)), 2),
                    "logp": round(float(props.get("logp", 0.0)), 2),
                    "qed": round(float(props.get("qed", 0.0)), 3),
                    "tpsa": round(float(props.get("tpsa", 0.0)), 1),
                }
            )
            if len(passed) >= max_products:
                break
        else:
            filtered_out += 1

    return {
        "success": True,
        "num_enumerated": len(raw_products),
        "num_passed_gates": len(passed),
        "filtered_out": filtered_out,
        "products": passed,
    }
