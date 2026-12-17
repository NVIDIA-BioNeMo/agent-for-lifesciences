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

"""Conserved waters from a restrained MD run, made into a docking receptor.

The sibling of ``shared_waters`` in ``pocket.py``, and the answer to the case it
cannot handle. ``shared_waters`` keeps a water that two co-crystals agree on,
which needs two co-crystals and needs the depositor to have modelled the
water; CDK9's 3BLQ at 2.90 A has no site water at all, so there is nothing for
it to agree on. A simulation puts water wherever water goes.

The MD service clusters the run and writes every site above an occupancy
floor, with per-partner hydrogen-bond fractions (``hydration_sites.json``).
This module decides which of those to keep and writes them into a receptor.
It applies thresholds and nothing else, so a different cutoff is a re-read of
the JSON rather than another simulation.

The thresholds follow Rudling, Orro and Carlsson (J. Chem. Inf. Model. 2018,
58, 350). Occupancy is calibrated against crystallography there: the fraction
of sites matching a crystal water rose roughly linearly with occupancy
(R^2 = 0.85), and above 0.86 three in four did. Bridging waters -- the ones
docking needs -- ran at higher occupancy than the rest and made two or more
hydrogen bonds, which is what the hydrogen-bond threshold selects for.

Frames. The sites are reported in the equilibrated system's frame, and a
receptor is usually some other structure: the crystal the docking box was
drawn on. Even the structure that was equilibrated is not in the system's
frame any more, because the equilibration ends with an unrestrained stage in
which the protein is free to drift and turn. So every move between the two
goes through a superposition, and it fits on the pocket rather than the whole
chain -- ``benchmarks/FINDINGS.md`` records a whole-chain fit leaving
phosphoglycerate kinase's pocket misregistered by 1.78 A, which is more than
the 1 A a hydration site is wide.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .pocket import PocketError, receptor_pdb

# Measured, not assumed. Against the six binding-site waters of BRD4 6SWQ, from a
# 4 ns apo run that saw none of them (``scripts/hydration_vs_crystal.py``):
#
#   occupancy >= 0.4-0.7, >= 1 bond    8 sites   50% of waters, 67% of bridging
#   occupancy >= 0.8,     >= 1 bond    2 sites   17% of waters,  0% of bridging
#   any occupancy,        >= 2 bonds   1 site     0% of waters,  0% of bridging
#
# Two bonds is the wrong criterion for an apo run, and not marginally. Rudling
# counts the bonds a bridging water makes in the *complex*, where one of them is
# to the ligand; simulate the pocket empty and that coordination is free, so
# demanding two protein bonds selects against the very waters the ligand will
# come and bridge to. One bond, and 0.5 occupancy -- the cutoff Rudling found
# raised the predictive rate from 51% to 64% -- keeps all of them here.
DEFAULT_MIN_OCCUPANCY = 0.5
DEFAULT_MIN_HBONDS = 1
DEFAULT_HBOND_OCCUPANCY = 0.5

# Superposition. The pocket fit is the one that matters; it falls back to the
# whole chain only when the pocket has too few matched atoms to define a frame.
POCKET_FIT_RADIUS = 14.0
MIN_POCKET_FIT_ATOMS = 12
# A fit this poor means the two structures do not share a pocket conformation,
# and a hydration map does not survive that: Yang, Hu and Lill (2014) found only
# about a third of sites reproduce between binding sites 1.0-1.5 A apart.
MAX_FIT_RMS = 1.0

# A placed water this close to a receptor heavy atom is inside the protein.
CLASH_DISTANCE = 2.2


class HydrationError(ValueError):
    """The hydration sites could not be read, matched, or placed."""


@dataclass
class Decision:
    """One site, and why it was kept or not."""

    index: int
    occupancy: float
    hbonds: int
    center: np.ndarray
    kept: bool
    reason: str
    partners: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "occupancy": round(self.occupancy, 3),
            "hbonds": self.hbonds,
            "partners": self.partners,
            "center_a": [round(float(v), 3) for v in self.center],
            "kept": self.kept,
            "reason": self.reason,
        }


def protein_only(pdb_text: str | bytes) -> str:
    """The ATOM records of a simulated system, without its solvent.

    A solvated system is mostly water, and past 9,999 residues OpenMM numbers
    them in hybrid-36 ("A000"), which a PDB parser reads as a broken integer
    and refuses the whole file for. The superposition only ever wants protein
    CA atoms, so the solvent is dropped before parsing rather than after --
    which also turns a 6 MB parse into a small one.
    """
    if isinstance(pdb_text, bytes):
        pdb_text = pdb_text.decode("utf-8", "replace")
    kept = [line for line in pdb_text.splitlines() if line.startswith(("ATOM", "TER"))]
    if not kept:
        raise HydrationError("The simulated system has no ATOM records to superpose on.")
    return "\n".join(kept) + "\nEND\n"


def load_sites(content: str | bytes) -> dict[str, Any]:
    """Parse a ``hydration_sites.json`` and check it is one."""
    try:
        report = json.loads(content)
    except (TypeError, ValueError) as exc:
        raise HydrationError(f"Not a hydration-site report: {exc}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("sites"), list):
        raise HydrationError("Not a hydration-site report: it has no 'sites' list.")
    return report


def filter_sites(
    sites: list[dict[str, Any]],
    min_occupancy: float = DEFAULT_MIN_OCCUPANCY,
    min_hbonds: int = DEFAULT_MIN_HBONDS,
    hbond_occupancy: float = DEFAULT_HBOND_OCCUPANCY,
) -> list[Decision]:
    """Every site with a verdict, best-occupied first.

    A hydrogen bond counts when its partner is bonded for at least
    ``hbond_occupancy`` of the run. ``min_hbonds=0`` keeps on occupancy alone.
    """
    if not 0.0 <= min_occupancy <= 1.0:
        raise HydrationError(f"min_occupancy must be between 0 and 1, not {min_occupancy}.")
    if not 0.0 <= hbond_occupancy <= 1.0:
        raise HydrationError(f"hbond_occupancy must be between 0 and 1, not {hbond_occupancy}.")
    if min_hbonds < 0:
        raise HydrationError(f"min_hbonds cannot be negative, not {min_hbonds}.")

    decisions = []
    for site in sites:
        occupancy = float(site.get("occupancy", 0.0))
        partners = [h["partner"] for h in site.get("hbonds") or []
                    if float(h.get("fraction", 0.0)) >= hbond_occupancy]
        center = np.asarray(site.get("center_a"), dtype=float)
        if center.shape != (3,):
            raise HydrationError(f"Site {site.get('index')} has no usable center_a.")
        if occupancy < min_occupancy:
            kept, reason = False, f"occupancy {occupancy:.2f} < {min_occupancy:g}"
        elif len(partners) < min_hbonds:
            kept, reason = False, (f"{len(partners)} hydrogen bond(s) held >= {hbond_occupancy:g} "
                                   f"of the run, needs {min_hbonds}")
        else:
            kept, reason = True, "kept"
        decisions.append(Decision(index=int(site.get("index", len(decisions))), occupancy=occupancy,
                                  hbonds=len(partners), center=center, kept=kept, reason=reason,
                                  partners=partners))
    decisions.sort(key=lambda d: d.occupancy, reverse=True)
    return decisions


@dataclass
class Transform:
    """``reference ~= mobile @ rotation + translation``, and how well it fits."""

    rotation: np.ndarray
    translation: np.ndarray
    rms: float
    atoms: int
    scope: str  # "pocket" or "chain"

    def apply(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points, dtype=float) @ self.rotation + self.translation

    def inverse(self) -> "Transform":
        rotation = self.rotation.T
        return Transform(rotation, -self.translation @ rotation, self.rms, self.atoms, self.scope)


def _standard_residues(model: Any) -> list[tuple[Any, str, np.ndarray]]:
    """Residue, name and CA position for every standard residue, in file order."""
    from Bio.PDB.Polypeptide import is_aa

    return [(residue, residue.get_resname().strip().upper(), np.asarray(residue["CA"].coord, dtype=float))
            for chain in model for residue in chain
            if is_aa(residue, standard=True) and "CA" in residue]


def _alphas(model: Any) -> list[tuple[str, np.ndarray]]:
    """Residue name and CA position for every standard residue, in file order."""
    return [(name, coord) for _, name, coord in _standard_residues(model)]


def _matched_residue_map(mobile: Any, reference: Any) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """Map mobile residue keys onto reference ``chain:RESNAMEseqins`` labels."""
    a, b = _standard_residues(mobile), _standard_residues(reference)
    matcher = difflib.SequenceMatcher(a=[n for _, n, _ in a], b=[n for _, n, _ in b], autojunk=False)
    by_chain: dict[tuple[str, str], str] = {}
    by_res_only: dict[str, str] = {}
    ambiguous_res_only: set[str] = set()
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            res_m, name_m, _ = a[block.a + k]
            res_r, name_r, _ = b[block.b + k]
            m_chain = res_m.get_parent().id
            m_ins = res_m.id[2].strip()
            m_tag = f"{name_m}{res_m.id[1]}{m_ins}"
            r_chain = res_r.get_parent().id
            r_ins = res_r.id[2].strip()
            r_label = f"{r_chain}:{name_r}{res_r.id[1]}{r_ins}"
            by_chain[(m_chain, m_tag)] = r_label
            if m_tag in by_res_only and by_res_only[m_tag] != r_label:
                ambiguous_res_only.add(m_tag)
            else:
                by_res_only[m_tag] = r_label
    for dup in ambiguous_res_only:
        by_res_only.pop(dup, None)
    return by_chain, by_res_only


def _remap_partner(
    label: str,
    by_chain: dict[tuple[str, str], str],
    by_res_only: dict[str, str],
) -> str:
    """Remap ``chain:RES123:ATOM`` from a renumbered MD system into receptor numbering."""
    parts = label.split(":")
    if len(parts) != 3:
        return label
    chain, res_tag, atom = parts
    mapped = by_chain.get((chain, res_tag.upper())) or by_res_only.get(res_tag.upper())
    return f"{mapped}:{atom}" if mapped else label


def ca_pairs(mobile: Any, reference: Any) -> tuple[np.ndarray, np.ndarray]:
    """Corresponding CA positions, matched by sequence rather than by number.

    An MD system comes back renumbered: OpenMM writes residues from 1 and makes
    up its own chain ids, so matching on residue number would pair the wrong
    atoms without complaint. The residue-name sequences are aligned instead,
    which also survives a residue PDBFixer added or a terminus it trimmed.
    """
    a, b = _alphas(mobile), _alphas(reference)
    matcher = difflib.SequenceMatcher(a=[n for n, _ in a], b=[n for n, _ in b], autojunk=False)
    pairs = [(a[block.a + k][1], b[block.b + k][1])
             for block in matcher.get_matching_blocks() for k in range(block.size)]
    if len(pairs) < 3:
        raise HydrationError("The two structures share too few residues to superpose.")
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


def _kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    mc, tc = mobile.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    d = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, d]) @ vt
    translation = tc - mc @ rotation
    rms = float(np.sqrt((((mobile @ rotation + translation) - target) ** 2).sum(axis=1).mean()))
    return rotation, translation, rms


def pocket_transform(mobile: Any, reference: Any, around: Optional[np.ndarray] = None,
                     radius: float = POCKET_FIT_RADIUS) -> Transform:
    """Superpose ``mobile`` onto ``reference``, on the pocket around ``around``.

    ``around`` is a point in the reference's frame. Without one, or with too
    few matched atoms near it, the fit falls back to every matched CA and says
    so in ``scope``.
    """
    moving, fixed = ca_pairs(mobile, reference)
    scope = "chain"
    if around is not None:
        near = np.linalg.norm(fixed - np.asarray(around, dtype=float), axis=1) <= radius
        if near.sum() >= MIN_POCKET_FIT_ATOMS:
            moving, fixed, scope = moving[near], fixed[near], "pocket"
    rotation, translation, rms = _kabsch(moving, fixed)

    return Transform(rotation, translation, rms, len(moving), scope)


def conserved_waters(
    report: dict[str, Any],
    receptor_model: Any,
    system_model: Optional[Any] = None,
    min_occupancy: float = DEFAULT_MIN_OCCUPANCY,
    min_hbonds: int = DEFAULT_MIN_HBONDS,
    hbond_occupancy: float = DEFAULT_HBOND_OCCUPANCY,
) -> dict[str, Any]:
    """Thresholds applied, sites carried into the receptor's frame, receptor written.

    ``system_model`` is the simulated system the sites are reported in. Without
    it the sites are assumed to be in the receptor's frame already, which is
    only true when the receptor is the very structure that was equilibrated and
    it has not moved since -- rare enough that leaving it out is worth a
    warning rather than a default.
    """
    decisions = filter_sites(report.get("sites") or [], min_occupancy, min_hbonds, hbond_occupancy)
    kept = [d for d in decisions if d.kept]
    warnings: list[str] = []

    transform = None
    if system_model is not None:
        by_chain, by_res_only = _matched_residue_map(system_model, receptor_model)
        if by_chain or by_res_only:
            for decision in decisions:
                decision.partners = [
                    _remap_partner(partner, by_chain, by_res_only)
                    for partner in decision.partners
                ]
        centroid = np.mean([d.center for d in kept], axis=0) if kept else None
        # Fit the system onto the receptor; the sites travel the same way.
        transform = pocket_transform(system_model, receptor_model, around=None)
        if centroid is not None:
            in_receptor = transform.apply(centroid)
            transform = pocket_transform(system_model, receptor_model, around=in_receptor)
        if transform.rms > MAX_FIT_RMS:
            warnings.append(
                f"The simulated system and the receptor superpose at {transform.rms:.2f} A "
                f"on {transform.atoms} {transform.scope} CA atoms, over the {MAX_FIT_RMS:g} A "
                "a hydration site is meaningful within: these are not the same pocket "
                "conformation, and the sites may land in the wrong place."
            )
        if transform.scope == "chain":
            warnings.append("Too few residues near the site to fit on the pocket; fitted on the whole chain.")
    else:
        warnings.append(
            "No simulated system given, so the sites were taken to be in the receptor's frame "
            "already. That holds only if the receptor is the structure that was equilibrated."
        )

    centers = np.array([d.center for d in kept], dtype=float).reshape(-1, 3)
    if transform is not None and len(centers):
        centers = transform.apply(centers)

    text, placed = hydrate_receptor(receptor_model, centers) if len(centers) else ("", [])
    for decision, record in zip(kept, placed):
        if not record["placed"]:
            decision.kept, decision.reason = False, record["reason"]
    if not text:
        text = receptor_pdb(receptor_model)

    motion = (report.get("site_motion_a") or {}).get("deformation_a_max")
    if motion is not None and motion > 0.5:
        warnings.append(
            f"The binding site deformed by up to {motion:.2f} A during the run, over the 0.5 A "
            "hydration sites reproduce within; the restraint was too weak to trust these."
        )

    return {
        "receptor_pdb": text,
        "decisions": [d.as_dict() for d in decisions],
        "kept": sum(1 for d in decisions if d.kept),
        "considered": len(decisions),
        "fit": None if transform is None else {
            "rms_a": round(transform.rms, 3), "atoms": transform.atoms, "scope": transform.scope},
        "warnings": warnings,
        "thresholds": {"min_occupancy": min_occupancy, "min_hbonds": min_hbonds,
                       "hbond_occupancy": hbond_occupancy},
        "frames": report.get("frames"),
        "restraint": report.get("restraint"),
    }


def hydrate_receptor(model: Any, centers: np.ndarray, chain_id: str = "W") -> tuple[str, list[dict]]:
    """The receptor's protein plus one water oxygen per centre, as PDB text.

    ``centers`` must already be in ``model``'s frame. Waters go into a chain of
    their own and are written through ``pocket.build_receptor``, the one place
    that decides which non-protein residues reach a receptor; a water
    that lands inside the protein is refused rather than written, because Vina
    would score the clash as part of the pocket.
    """
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue

    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    heavy = np.array([atom.coord for atom in model.get_atoms()
                      if atom.element != "H" and atom.get_parent().id[0] == " "], dtype=float)
    if chain_id in [chain.id for chain in model]:
        raise HydrationError(f"The receptor already has a chain '{chain_id}'; pick another chain_id.")
    chain = Chain(chain_id)
    placed: list[dict] = []
    for number, center in enumerate(centers, start=1):
        clash = float(np.linalg.norm(heavy - center, axis=1).min()) if len(heavy) else float("inf")
        if clash < CLASH_DISTANCE:
            placed.append({"number": number, "placed": False,
                           "reason": f"{clash:.2f} A from a receptor heavy atom"})
            continue
        residue = Residue(("W", number, " "), "HOH", " ")
        residue.add(Atom("O", center, 0.0, 1.0, " ", "O", number, element="O"))
        chain.add(residue)
        placed.append({"number": number, "placed": True, "reason": "placed"})
    model.add(chain)
    try:
        # build_receptor, so prepare_receptor and this write receptors one way;
        # metals off, because this receptor has only ever carried protein and water.
        from .pocket import build_receptor, residue_label

        labels = [residue_label(residue) for residue in chain]
        text, _report = build_receptor(model, None, labels, keep_metals=False)
        return text, placed
    finally:
        model.detach_child(chain.id)
