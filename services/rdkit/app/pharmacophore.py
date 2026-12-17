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

"""The pharmacophore features a posed ligand presents, where it presents them.

The ligand half of a structure-based pharmacophore. RDKit's feature factory
already knows which atoms are donors, acceptors, aromatic rings and hydrophobes;
what this module adds is the vocabulary the rest of the stack speaks and the
geometry a feature needs beyond a position.

Three decisions, each of which could have gone another way:

**A fixed six-family vocabulary, not RDKit's eight.** ``BaseFeatures.fdef``
emits ``Donor``, ``Acceptor``, ``NegIonizable``, ``PosIonizable``, ``ZnBinder``,
``Aromatic``, ``Hydrophobe`` and ``LumpedHydrophobe``. Two of those are the same
idea at different grain -- a ``LumpedHydrophobe`` is the centroid of a ring that
also emits a ``Hydrophobe`` per atom -- so both map to ``hydrophobic`` and the
caller's clustering decides what survives. ``ZnBinder`` is dropped unless the
receptor actually has a metal, because every thiol and carboxylate in a library
is a zinc binder in a pocket that contains no zinc. The remaining names are the
ones LigandScout, Catalyst and Pharao all use, so a model written here can be
read as a ``.pml`` without a translation table.

**Aromatics carry a ring-plane normal.** A pharmacophore feature is not only a
position: an aromatic ring engaged face-on and the same ring engaged edge-on are
different interactions, and the distinction is the plane's orientation. RDKit
gives the centroid; the normal is computed here by singular value decomposition
of the ring's atoms, which is the direction of least variance and is therefore
defined even for the slightly non-planar rings a docked pose produces.

**Donor and acceptor projected points are deliberately absent.** A hydrogen
bond's direction depends on both partners, and this service sees one. Computing
it from the ligand alone is the approximation Pharmer documents and the backend
does not have to make: it holds the receptor and PLIP's protein-side coordinate,
so it can put the projected point on the atom the bond actually reaches. Writing
a ligand-only guess here would be a number that looks like the real thing.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

# The vocabulary every other module speaks. RDKit's family names on the left.
FAMILY_MAP: dict[str, str] = {
    "Donor": "donor",
    "Acceptor": "acceptor",
    "Aromatic": "aromatic",
    "Hydrophobe": "hydrophobic",
    "LumpedHydrophobe": "hydrophobic",
    "PosIonizable": "cation",
    "NegIonizable": "anion",
    "ZnBinder": "metal",
}

#: The families a caller may ask for, in the order a report lists them.
FAMILIES: tuple[str, ...] = (
    "donor",
    "acceptor",
    "aromatic",
    "hydrophobic",
    "cation",
    "anion",
)

#: ``metal`` is excluded from :data:`FAMILIES` because a zinc binder with no
#: zinc to bind is noise; it is emitted only when ``include_metal`` is set.
METAL_FAMILY = "metal"

#: Rings smaller than this cannot define a plane worth orienting.
MIN_RING_ATOMS = 3

MAX_SDF_BYTES = 8 * 1024 * 1024


class PharmacophoreError(ValueError):
    """The ligand could not be featurised; the message names the fix."""


_FACTORY: Any = None


def feature_factory() -> Any:
    """RDKit's base feature factory, built once.

    Building it parses an fdef off disk, which is wasted work per request in a
    service that featurises a library one molecule at a time.
    """
    global _FACTORY
    if _FACTORY is None:
        from rdkit import RDConfig
        from rdkit.Chem import ChemicalFeatures

        path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        if not os.path.exists(path):
            raise PharmacophoreError(
                f"RDKit's BaseFeatures.fdef is not at {path}; this build of RDKit "
                "cannot perceive pharmacophore features."
            )
        _FACTORY = ChemicalFeatures.BuildFeatureFactory(path)
    return _FACTORY


def ring_normal(positions: Any) -> Optional[list[float]]:
    """Unit normal of the plane through ``positions``, or None if undefined.

    By SVD rather than a cross product of three atoms: a docked aromatic ring is
    never exactly planar, and three atoms chosen arbitrarily out of six give a
    normal that wobbles with the choice. The least-variance direction uses every
    atom and is stable.
    """
    import numpy as np

    points = np.asarray(positions, dtype=float)
    if points.shape[0] < MIN_RING_ATOMS:
        return None
    centred = points - points.mean(axis=0)
    try:
        _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    normal = np.asarray(vt[-1], dtype=float)
    length = float(np.linalg.norm(normal))
    if not length:
        return None
    normal = normal / length
    # Sign is arbitrary for a plane. Fix it so two runs on the same ring agree,
    # which matters when a feature is matched across poses.
    first = next((v for v in normal if abs(v) > 1e-9), 0.0)
    if first < 0:
        normal = -normal
    return [round(float(v), 4) for v in normal]


def _read(sdf: str) -> Any:
    """The first record of an SDF, with its conformer, hydrogens added.

    Hydrogens because RDKit's donor definitions are written against explicit
    ones; added with ``addCoords`` so a donor's position stays on the pose
    rather than at the origin.
    """
    from rdkit import Chem

    if not sdf or not sdf.strip():
        raise PharmacophoreError("No SDF content was given.")
    if len(sdf.encode("utf-8")) > MAX_SDF_BYTES:
        raise PharmacophoreError(
            f"The SDF exceeds the {MAX_SDF_BYTES // (1024 * 1024)}MB limit."
        )

    supplier = Chem.SDMolSupplier()
    supplier.SetData(sdf, sanitize=True, removeHs=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        raise PharmacophoreError(
            "The SDF could not be parsed into a molecule. A docked pose written "
            "without bond orders is the usual cause."
        )
    if not mol.GetNumConformers():
        raise PharmacophoreError(
            "The molecule carries no 3D conformer, so its features have no "
            "position. Dock or embed it first."
        )
    try:
        mol = Chem.AddHs(mol, addCoords=True)
    except Exception as exc:  # noqa: BLE001
        raise PharmacophoreError(f"Hydrogens could not be added: {exc}") from exc
    return mol


def _unit(vec: Any) -> Optional[Any]:
    """Normalize a 3D vector, returning None if near-zero."""
    import numpy as np

    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-6:
        return None
    return arr / norm


def _donor_vectors(mol: Any, conformer: Any, atom_ids: list[int]) -> list[list[float]]:
    """Unit D->H vectors for explicit hydrogens bonded to donor heavy atoms."""
    import numpy as np

    vectors: list[list[float]] = []
    for idx in atom_ids:
        atom = mol.GetAtomWithIdx(idx)
        d_pos = np.asarray(list(conformer.GetAtomPosition(idx)), dtype=float)
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() == 1:
                h_pos = np.asarray(
                    list(conformer.GetAtomPosition(nbr.GetIdx())), dtype=float
                )
                u = _unit(h_pos - d_pos)
                if u is not None:
                    vectors.append([round(float(v), 4) for v in u])
    return vectors


def _acceptor_vectors(mol: Any, conformer: Any, atom_ids: list[int]) -> list[list[float]]:
    """Unit lone-pair / anti-neighbor direction vectors for acceptor heavy atoms.

    - 1 bonded neighbor (e.g. carbonyl C=O, nitrile C#N): anti-neighbor axis
      (A - nbr), centered between the sp2 lone pairs so H-bond approach angles
      of 120-180 deg lie within 60 deg of this vector.
    - 2 bonded neighbors:
      * sp2 (e.g. pyridine, imine): in-plane outward bisector -(u1 + u2).
      * sp3 (e.g. ether, hydroxyl): two tetrahedral lone-pair unit vectors at
        +/-54.74 deg out of the neighbor plane along the outward bisector.
    - 3 bonded neighbors (e.g. tertiary amine): outward apex -(u1 + u2 + u3).
    """
    import math
    import numpy as np
    from rdkit import Chem

    vectors: list[list[float]] = []
    for idx in atom_ids:
        atom = mol.GetAtomWithIdx(idx)
        a_pos = np.asarray(list(conformer.GetAtomPosition(idx)), dtype=float)
        nbrs = list(atom.GetNeighbors())
        if not nbrs:
            continue
        bond_vecs = []
        for nbr in nbrs:
            n_pos = np.asarray(
                list(conformer.GetAtomPosition(nbr.GetIdx())), dtype=float
            )
            u = _unit(n_pos - a_pos)
            if u is not None:
                bond_vecs.append(u)
        if not bond_vecs:
            continue

        if len(bond_vecs) == 1:
            u = _unit(-bond_vecs[0])
            if u is not None:
                vectors.append([round(float(v), 4) for v in u])
        elif len(bond_vecs) == 2:
            bisector = _unit(-(bond_vecs[0] + bond_vecs[1]))
            if bisector is None:
                continue
            hyb = atom.GetHybridization()
            if hyb == Chem.rdchem.HybridizationType.SP3:
                perp = _unit(np.cross(bond_vecs[0], bond_vecs[1]))
                if perp is not None:
                    half_tet = math.radians(54.7356)
                    c, s = math.cos(half_tet), math.sin(half_tet)
                    for sign in (1.0, -1.0):
                        lp = _unit(c * bisector + sign * s * perp)
                        if lp is not None:
                            vectors.append([round(float(v), 4) for v in lp])
                    continue
            vectors.append([round(float(v), 4) for v in bisector])
        else:
            apex = _unit(-sum(bond_vecs))
            if apex is not None:
                vectors.append([round(float(v), 4) for v in apex])
    return vectors


def heavy_atom_positions(mol: Any, conf_id: int = -1) -> list[list[float]]:
    """3D coordinates of all heavy atoms (Z > 1) in ``mol``'s conformer."""
    conformer = mol.GetConformer(conf_id)
    out: list[list[float]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            pos = conformer.GetAtomPosition(atom.GetIdx())
            out.append([
                round(float(pos.x), 3),
                round(float(pos.y), 3),
                round(float(pos.z), 3),
            ])
    return out


def features_for_molecule(
    mol: Any,
    *,
    families: Optional[tuple[str, ...]] = None,
    include_metal: bool = False,
    conf_id: int = -1,
) -> list[dict[str, Any]]:
    """Every pharmacophore feature on one posed molecule.

    Heavy-atom ids only: a donor reported on its hydrogen is a position the
    receptor's partner does not sit at, and every consumer of this works in
    heavy atoms.
    """
    import numpy as np

    wanted = set(families or FAMILIES)
    if include_metal:
        wanted.add(METAL_FAMILY)

    conformer = mol.GetConformer(conf_id)
    out: list[dict[str, Any]] = []
    for feature in feature_factory().GetFeaturesForMol(mol, confId=conf_id):
        family = FAMILY_MAP.get(feature.GetFamily())
        if family is None or family not in wanted:
            continue
        atom_ids = [
            int(i)
            for i in feature.GetAtomIds()
            if mol.GetAtomWithIdx(int(i)).GetAtomicNum() > 1
        ]
        if not atom_ids:
            continue
        position = feature.GetPos(conf_id)
        entry: dict[str, Any] = {
            "family": family,
            "type": feature.GetType(),
            "atom_ids": atom_ids,
            "position": [
                round(float(position.x), 3),
                round(float(position.y), 3),
                round(float(position.z), 3),
            ],
            "normal": None,
            "direction_vectors": None,
        }
        if family == "aromatic":
            entry["normal"] = ring_normal(
                np.array(
                    [list(conformer.GetAtomPosition(i)) for i in atom_ids],
                    dtype=float,
                )
            )
        elif family == "donor":
            dvecs = _donor_vectors(mol, conformer, atom_ids)
            entry["direction_vectors"] = dvecs or None
        elif family == "acceptor":
            avecs = _acceptor_vectors(mol, conformer, atom_ids)
            entry["direction_vectors"] = avecs or None
        out.append(entry)

    order = {name: i for i, name in enumerate((*FAMILIES, METAL_FAMILY))}
    out.sort(key=lambda e: (order.get(e["family"], 99), e["atom_ids"]))
    return out


def perceive(
    sdf: str,
    *,
    families: Optional[list[str]] = None,
    include_metal: bool = False,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Featurise one posed ligand.

    Returns ``(report, None)`` or ``(None, error)``, the convention the rest of
    this service uses.
    """
    try:
        requested: Optional[tuple[str, ...]] = None
        if families:
            unknown = sorted(set(families) - set(FAMILIES) - {METAL_FAMILY})
            if unknown:
                return None, (
                    f"Unknown feature families: {', '.join(unknown)}. "
                    f"Known families are {', '.join(FAMILIES)}."
                )
            requested = tuple(families)
        mol = _read(sdf)
        found = features_for_molecule(
            mol, families=requested, include_metal=include_metal
        )
        heavy_coords = heavy_atom_positions(mol)
    except PharmacophoreError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Featurising the ligand failed")
        return None, f"{type(exc).__name__}: {exc}"

    counts: dict[str, int] = {}
    for entry in found:
        counts[entry["family"]] = counts.get(entry["family"], 0) + 1
    from rdkit import Chem

    return {
        "features": found,
        "heavy_atom_positions": heavy_coords,
        "counts": counts,
        "num_heavy_atoms": len(heavy_coords),
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
    }, None
