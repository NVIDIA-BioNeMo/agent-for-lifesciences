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

"""The waters several co-crystal structures agree on.

The crystallographic route to a binding site's structural water, and the
sibling of :mod:`.hydration`, which gets there by simulation. A water seen in
every co-crystal of a site -- paralogs, or the same protein with different
ligands -- is the closest thing to a "structural water" label the PDB gives.
Each is reported as seen in k of N structures, the crystallographic analogue of
an MD site's occupancy, so the two routes answer in the same terms.

Superposition is on the pocket, with residues paired by a sequence alignment of
the two chains. Not ``hydration.ca_pairs``, which pairs runs of identical
residue names: correct for an MD system against its own crystal, and wrong
across paralogs, where it put BRD4 BD1 onto BD2 at 1.67 A and COX-1 onto COX-2
at 5.4 A. Aligned, those are 0.88 and 0.64 A (``benchmarks/FINDINGS.md``,
2026-11-08). Nor ``pocket.shared_waters``, which fits the whole chain and then
matches at 1.5 A -- a threshold applied after an alignment coarser than itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np

from .hydration import Transform, _kabsch
from .pocket import PocketError, residue_label, waters

# Two waters are the same water within this, once the pockets are superposed.
MATCH_A = 1.0
# A water belongs to the site when it is this close to the anchor's heavy atoms.
SITE_RADIUS_A = 5.0
# Superpose on the reference residues whose CA is this close to the site centre,
# or on every aligned residue when fewer than MIN_FIT_PAIRS are.
FIT_RADIUS_A = 14.0
MIN_FIT_PAIRS = 12
# A hydrogen bond, heavy atom to heavy atom: crystal waters carry no hydrogens.
PARTNER_A = 3.5
MAX_STRUCTURES = 12
# Two anchors describe one site when, superposed, some atom of one comes this
# close to some atom of the other. Different ligands in one pocket overlap (on
# PGK, ATP and the CACHE compound come within 0.6 A); a ligand in another site
# does not (3PG sits 14 A from either).
MAX_ANCHOR_GAP_A = 4.0
# Past this, water positions are not determined by the data: a 9.9 A entry
# votes as loudly as a 1.4 A one and vetoes every water at min_fraction 1.0.
DEFAULT_MAX_RESOLUTION_A = 3.5
# Placeholder headers (such as CACHE #7's PGK2_cmp21_1.pdb at 9.90 A with 609
# ordered waters) declare an unphysically coarse resolution while modelling
# dozens to hundreds of discrete waters. Warn loudly rather than auto-dropping.
SENTINEL_RESOLUTION_A = 9.0
SENTINEL_MIN_WATERS = 50


class CrystalWatersError(PocketError):
    """The structures could not be compared; the message names the fix."""


@dataclass
class StructureSpec:
    """One co-crystal and how to find its site."""

    label: str
    chain: str | None = None
    ligand: str | None = None
    pocket_residues: list[int] = field(default_factory=list)
    group: str | None = None


_LIGAND_WITH_NUM = re.compile(r"^([A-Z0-9]{1,3})[\s:]?(-?\d+)$")


def _parse_ligand_spec(model: Any, raw: str) -> tuple[str | None, str, int | None]:
    """Normalize ligand specs like ``'LIG'``, ``'LIG501'``, ``'A/LIG501'``, or ``'A:LIG'``.

    Exact residue names in ``model`` (including CCD codes ending in digits like
    ``'7QZ'`` or ``'1N1'``) always win before splitting trailing digits into a
    residue number.
    """
    text = raw.strip().upper()
    lig_chain: str | None = None
    if "/" in text:
        prefix, _, rest = text.partition("/")
        if prefix and rest:
            lig_chain, text = prefix.strip(), rest.strip()
    elif ":" in text:
        prefix, _, rest = text.partition(":")
        if prefix and rest and not rest.lstrip("-").isdigit():
            lig_chain, text = prefix.strip(), rest.strip()

    present_resnames = {
        r.get_resname().strip().upper()
        for ch in model
        for r in ch
        if r.id[0] != " "
    }
    if text in present_resnames:
        return lig_chain, text, None

    match = _LIGAND_WITH_NUM.match(text)
    if match:
        resname, num_str = match.group(1), match.group(2)
        if resname in present_resnames:
            return lig_chain, resname, int(num_str)
    return lig_chain, text, None


def _matching_ligand_copies(model: Any, raw: str) -> tuple[str | None, str, int | None, list[tuple[str, Any]]]:
    lig_chain, resname, resnum = _parse_ligand_spec(model, raw)
    copies = [
        (ch.id, r)
        for ch in model
        for r in ch
        if r.get_resname().strip().upper() == resname
        and (resnum is None or r.id[1] == resnum)
    ]
    if lig_chain:
        filtered = [c for c in copies if c[0] == lig_chain]
        if filtered:
            copies = filtered
    return lig_chain, resname, resnum, copies


def protein_chains(model: Any) -> list[str]:
    from Bio.PDB.Polypeptide import is_aa

    return [ch.id for ch in model
            if any(r.id[0] == " " and is_aa(r, standard=True) for r in ch)]


def resolve_chain(model: Any, spec: StructureSpec) -> str:
    chains = protein_chains(model)
    if not chains:
        raise CrystalWatersError(f"{spec.label}: no protein chain in the structure.")
    if spec.chain:
        if spec.chain not in chains:
            raise CrystalWatersError(
                f"{spec.label}: no protein chain '{spec.chain}'; it has {', '.join(chains)}.")
        return spec.chain
    if spec.ligand:
        lig_chain, _resname, _resnum, copies = _matching_ligand_copies(model, spec.ligand)
        if lig_chain and lig_chain in chains:
            return lig_chain
        # If multiple protein chains exist (e.g. PGK1_cmp45_2.pdb chain A + chain B
        # fragment), pick the unique protein chain that hosts the named ligand.
        host_protein_chains = sorted({ch for ch, _ in copies if ch in chains})
        if len(chains) > 1 and len(host_protein_chains) == 1:
            return host_protein_chains[0]
    if len(chains) > 1:
        raise CrystalWatersError(
            f"{spec.label} has protein chains {', '.join(chains)}; name the one whose pocket "
            "you mean with 'chain'. Superposing every copy at once fits none of them.")
    return chains[0]


def _chain_sequence(model: Any, chain: str) -> list[tuple[Any, str]]:
    from Bio.PDB.Polypeptide import index_to_one, is_aa, three_to_index

    out = []
    for residue in model[chain]:
        if residue.id[0] != " " or not is_aa(residue, standard=True) or "CA" not in residue:
            continue
        try:
            code = index_to_one(three_to_index(residue.get_resname().strip().upper()))
        except (KeyError, ValueError):
            continue
        out.append((residue, code))
    return out


def aligned_ca_pairs(mobile: Any, reference: Any, chain_mobile: str,
                     chain_reference: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Corresponding CA positions, paired by a BLOSUM62 global alignment.

    End gaps are free, because two constructs of one domain are trimmed
    differently. Returns mobile CA, reference CA and the sequence identity over
    the aligned positions; nothing is renumbered.
    """
    from Bio.Align import PairwiseAligner, substitution_matrices

    seq_m = _chain_sequence(mobile, chain_mobile)
    seq_r = _chain_sequence(reference, chain_reference)
    if not seq_m or not seq_r:
        raise CrystalWatersError("A chain has no standard residues to align.")
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0
    aligner.end_gap_score = 0.0
    alignment = aligner.align("".join(c for _, c in seq_m), "".join(c for _, c in seq_r))[0]
    mobile_xyz, reference_xyz, identical = [], [], 0
    for (m0, m1), (r0, r1) in zip(*alignment.aligned):
        for k in range(m1 - m0):
            (res_m, code_m), (res_r, code_r) = seq_m[m0 + k], seq_r[r0 + k]
            mobile_xyz.append(res_m["CA"].coord)
            reference_xyz.append(res_r["CA"].coord)
            identical += code_m == code_r
    if len(mobile_xyz) < 3:
        raise CrystalWatersError("The two chains share too few aligned residues to superpose.")
    return (np.asarray(mobile_xyz, dtype=float), np.asarray(reference_xyz, dtype=float),
            identical / len(mobile_xyz))


def pocket_superposition(mobile: Any, reference: Any, chain_mobile: str, chain_reference: str,
                         center: np.ndarray, radius: float = FIT_RADIUS_A
                         ) -> tuple[Transform, float]:
    """``reference ~= mobile @ rotation + translation``, fitted on the pocket.

    ``center`` is the site centre in the reference's frame. Returns the
    transform and the sequence identity of the alignment it was fitted on.
    """
    moving, fixed, identity = aligned_ca_pairs(mobile, reference, chain_mobile, chain_reference)
    near = np.linalg.norm(fixed - np.asarray(center, dtype=float), axis=1) <= radius
    scope = "chain"
    if near.sum() >= MIN_FIT_PAIRS:
        moving, fixed, scope = moving[near], fixed[near], "pocket"
    rotation, translation, rms = _kabsch(moving, fixed)
    return Transform(rotation, translation, rms, len(moving), scope), identity


@dataclass
class Anchor:
    """What defines one structure's site, in that structure's own frame."""

    heavy: np.ndarray
    polar: np.ndarray
    polar_labels: list[str]
    center: np.ndarray
    description: str


def find_anchor(model: Any, chain: str, spec: StructureSpec) -> Anchor:
    """The anchor ligand's heavy atoms, or the named pocket residues'.

    Refuses a ligand bound in several chains when none is named: the centroid
    of several copies is not a pocket (6TL6 put it 30 A from every zinc).
    """
    if spec.ligand:
        lig_chain, wanted, resnum, copies = _matching_ligand_copies(model, spec.ligand)
        if not copies:
            present = sorted({r.get_resname().strip() for ch in model for r in ch if r.id[0].startswith("H_")})
            raise CrystalWatersError(
                f"{spec.label}: no {spec.ligand.strip().upper()} in the structure (hetero groups present: "
                f"{', '.join(present) or 'none'}). Was it fetched with keep_ligands=true?")
        preferred_chain = lig_chain or spec.chain
        if preferred_chain:
            copies = [c for c in copies if c[0] == preferred_chain] or copies
        if len({c for c, _ in copies}) > 1:
            raise CrystalWatersError(
                f"{spec.label}: {wanted} is bound in chains {', '.join(sorted({c for c, _ in copies}))}; "
                "name one with 'chain'.")
        atoms = [a for _, r in copies[:1] for a in r if a.element != "H"]
        what = f"{wanted} {copies[0][0]}{copies[0][1].id[1]}"
    elif spec.pocket_residues:
        numbers = {int(n) for n in spec.pocket_residues}
        atoms = [a for r in model[chain] if r.id[0] == " " and r.id[1] in numbers
                 for a in r if a.element != "H"]
        if not atoms:
            raise CrystalWatersError(f"{spec.label}: none of residues {sorted(numbers)} in chain {chain}.")
        what = f"residues {sorted(numbers)}"
    else:
        raise CrystalWatersError(f"{spec.label}: give a 'ligand' or 'pocket_residues' to define the site.")
    heavy = np.array([a.coord for a in atoms], dtype=float)
    polar_atoms = [a for a in atoms if a.element in ("N", "O")] if spec.ligand else []
    return Anchor(
        heavy=heavy,
        polar=np.array([a.coord for a in polar_atoms], dtype=float).reshape(-1, 3),
        polar_labels=[f"{a.get_parent().get_resname().strip()}:{a.get_id()}" for a in polar_atoms],
        center=heavy.mean(axis=0),
        description=what,
    )


@dataclass
class SiteWater:
    residue: Any
    label: str
    position: np.ndarray
    b_factor: float | None
    occupancy: float | None


def site_waters(model: Any, anchor: Anchor, radius: float = SITE_RADIUS_A) -> list[SiteWater]:
    """Deposited waters within ``radius`` of the anchor, from every chain.

    Every chain, because the CACHE files deposit their waters in a chain of
    their own and a search scoped to the protein's reports a dry site.
    """
    found = []
    for residue in waters(model):
        oxygen = next((a for a in residue if a.element == "O"), None)
        # Not `oxygen or ...`: a disordered atom's truth value is its len(), which raises.
        atom = oxygen if oxygen is not None else next(iter(residue), None)
        if atom is None:
            continue
        position = np.asarray(atom.coord, dtype=float)
        if float(np.linalg.norm(anchor.heavy - position, axis=1).min()) > radius:
            continue
        found.append(SiteWater(residue, residue_label(residue), position,
                               float(atom.get_bfactor()) if atom.get_bfactor() is not None else None,
                               float(atom.get_occupancy()) if atom.get_occupancy() is not None else None))
    return found


def match(a: np.ndarray, b: np.ndarray, threshold: float = MATCH_A) -> list[tuple[int, int, float]]:
    """One-to-one pairs closer than ``threshold``, closest first.

    One-to-one, because two waters 1.5 A apart are two waters, and a
    nearest-neighbour rule lets both claim one partner.
    """
    a = np.asarray(a, dtype=float).reshape(-1, 3)
    b = np.asarray(b, dtype=float).reshape(-1, 3)
    if not len(a) or not len(b):
        return []
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    pairs, used_a, used_b = [], set(), set()
    for flat in np.argsort(distances, axis=None):
        i, j = (int(v) for v in np.unravel_index(flat, distances.shape))
        d = float(distances[i, j])
        if d > threshold:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j, d))
    return pairs


@dataclass
class Cluster:
    """One water position and its copy in each structure that has it."""

    position: np.ndarray
    members: dict[int, tuple[SiteWater, np.ndarray]] = field(default_factory=dict)
    reference: SiteWater | None = None

    def refresh(self) -> None:
        if self.reference is None:
            self.position = np.mean([p for _, p in self.members.values()], axis=0)


def cluster_waters(carried: dict[int, list[tuple[SiteWater, np.ndarray]]], reference: int,
                   order: list[int], match_a: float = MATCH_A) -> list[Cluster]:
    """At most one water per structure per cluster, seeded from the reference.

    ``carried`` maps a structure to its site waters with their positions in the
    reference frame. Each later structure is matched one-to-one against the
    clusters so far; what it does not match starts clusters of its own, so a
    water present in several structures but not the reference is still found.
    A reference-seeded cluster sits on the deposited water; any other on the
    centroid of its members.
    """
    clusters = [Cluster(position=p, members={reference: (w, p)}, reference=w)
                for w, p in carried.get(reference, [])]
    for s in order:
        if s == reference:
            continue
        items = carried.get(s, [])
        positions = np.array([p for _, p in items], dtype=float).reshape(-1, 3)
        centres = np.array([c.position for c in clusters], dtype=float).reshape(-1, 3)
        matched = set()
        for i, j, _d in match(centres, positions, match_a):
            clusters[i].members[s] = items[j]
            clusters[i].refresh()
            matched.add(j)
        for j, item in enumerate(items):
            if j not in matched:
                clusters.append(Cluster(position=item[1], members={s: item}))
    return clusters


def _partners(model: Any, chain: str, point: np.ndarray, radius: float = PARTNER_A) -> list[str]:
    hits = []
    for residue in model[chain]:
        if residue.id[0] != " ":
            continue
        for atom in residue:
            if atom.element not in ("N", "O"):
                continue
            d = float(np.linalg.norm(atom.coord - point))
            if d <= radius:
                label = f"{chain}:{residue.get_resname().strip()}{residue.id[1]}{residue.id[2].strip()}:{atom.get_id()}"
                hits.append((d, label))
    return [label for _, label in sorted(hits)]


def _resolution(model: Any) -> float | None:
    header = getattr(model.get_parent(), "header", None) or {}
    value = header.get("resolution")
    return float(value) if isinstance(value, (int, float)) else None


@dataclass
class Outcome:
    """The report, plus what a receptor needs: the reference and its kept waters."""

    report: dict[str, Any]
    reference_model: Any
    reference_chain: str
    keep_labels: list[str]


def _check(models: list, specs: list, reference: int, site_radius_a: float, match_a: float,
           min_fraction: float) -> None:
    if len(models) != len(specs):
        raise CrystalWatersError("One spec per structure is needed.")
    if not 2 <= len(models) <= MAX_STRUCTURES:
        raise CrystalWatersError(f"Give 2 to {MAX_STRUCTURES} structures, not {len(models)}.")
    if not 0 <= reference < len(models):
        raise CrystalWatersError(f"reference must index a structure (0 to {len(models) - 1}).")
    if not 0.0 < min_fraction <= 1.0:
        raise CrystalWatersError(f"min_fraction must be in (0, 1], not {min_fraction}.")
    if match_a <= 0 or site_radius_a <= 0:
        raise CrystalWatersError("match_a and site_radius_a must be positive.")


def _too_coarse(resolution: float | None, limit: float | None) -> str:
    if limit is None or resolution is None or resolution <= limit:
        return ""
    return f"resolution {resolution:.2f} A, worse than the {limit:g} A limit"


#: Past this, an individual ordered water is not resolvable in the density, so
#: a structure that both states a resolution this coarse *and* models waters in
#: the site is contradicting itself.
WATER_RESOLVABLE_A = 3.0


def _contradicts_its_waters(resolution: float | None, site_waters: int,
                            label: str) -> str:
    """A structure whose stated resolution its own modelling rules out.

    Worth naming rather than acting on. CACHE #7's ``PGK2_cmp21_1.pdb`` states
    9.90 A in its one and only REMARK line while modelling 609 ordered waters
    with B-factors from 12.8 to 64.5 -- which cannot both be true. Excluded on
    that header, it took the other three copies of its pocket with it and the
    run failed with "no other structure can be compared", an error that points
    at the comparison rather than at the header nobody would think to doubt.
    """
    if resolution is None or resolution <= WATER_RESOLVABLE_A or not site_waters:
        return ""
    return (
        f"{label} states {resolution:.2f} A, at which an ordered water is not "
        f"resolvable, yet models {site_waters} of them in this site."
    )


#: Said once however many structures contradict themselves, because the four
#: chains of one file produce four identical complaints and the advice is the
#: same for all of them.
CONTRADICTION_ADVICE = (
    "A stated resolution that the structure's own waters rule out is usually a "
    "stripped or hand-written header rather than a bad structure. If it really "
    "is well resolved, raise max_resolution_a or set it to 0 to stop checking."
)


def _anchor_gap(carried: np.ndarray, reference: np.ndarray) -> float:
    """Closest approach of two anchors' atoms, in the reference frame."""
    return float(np.linalg.norm(carried[:, None, :] - reference[None, :, :], axis=2).min())


def _fit_row(transform: Transform, identity: float) -> dict[str, Any]:
    return {"rms_a": round(transform.rms, 3), "atoms": transform.atoms, "scope": transform.scope,
            "identity": round(identity, 3)}


def _is_sentinel_resolution(resolution: float | None, total_waters: int) -> bool:
    """Unphysical placeholder resolution (e.g. 9.90 A) paired with abundant ordered waters."""
    return (
        resolution is not None
        and resolution >= SENTINEL_RESOLUTION_A
        and total_waters >= SENTINEL_MIN_WATERS
    )


def consensus_waters(models: list, specs: list[StructureSpec], reference: int = 0,
                     site_radius_a: float = SITE_RADIUS_A, match_a: float = MATCH_A,
                     min_fraction: float = 1.0, max_fit_rms_a: float | None = None,
                     max_b_factor: float | None = None,
                     max_resolution_a: float | None = DEFAULT_MAX_RESOLUTION_A,
                     mode: str = "consensus") -> Outcome:
    """Every site water, with how many of the structures have it and whether to keep it.

    A structure is excluded, and named, when its resolution is worse than
    ``max_resolution_a`` (unless the header is an unphysical sentinel resolution
    >= 9.0 A alongside >= 50 ordered crystallographic waters, which warns rather
    than auto-dropping), when its pocket does not superpose within
    ``max_fit_rms_a``, or when its anchor lands in a different site from the
    reference's. ``max_resolution_a=None`` turns the first off.

    ``mode="differential"`` additionally classifies every cluster as
    ``target_unique``, ``shared``, or ``counter_unique`` across structure
    ``group`` labels (defaulting to ``"target"`` for ``reference`` and
    ``"counter"`` for all other structures).
    """
    _check(models, specs, reference, site_radius_a, match_a, min_fraction)
    if mode not in ("consensus", "differential"):
        raise CrystalWatersError(f"mode must be 'consensus' or 'differential', not '{mode}'.")
    max_fit = match_a if max_fit_rms_a is None else float(max_fit_rms_a)
    chains = [resolve_chain(m, s) for m, s in zip(models, specs)]
    anchors = [find_anchor(m, c, s) for m, c, s in zip(models, chains, specs)]
    ref_model, ref_chain, ref_anchor = models[reference], chains[reference], anchors[reference]

    structures, carried, included, warnings = [], {}, [], []
    contradictions: list[str] = []
    for i, (model, chain, spec, anchor) in enumerate(zip(models, chains, specs, anchors)):
        found = site_waters(model, anchor, site_radius_a)
        total_waters = len(waters(model))
        resolution = _resolution(model)
        sentinel = _is_sentinel_resolution(resolution, total_waters)
        group = spec.group or ("target" if i == reference else "counter")
        row = {"index": i, "label": spec.label, "chain": chain, "anchor": anchor.description,
               "site_waters": len(found), "total_waters": total_waters,
               "resolution_a": resolution, "sentinel_resolution": sentinel,
               "group": group if mode == "differential" else spec.group,
               "fit": None, "excluded": None}
        structures.append(row)
        if sentinel:
            warnings.append(
                f"{spec.label} states placeholder resolution {resolution:.2f} A while modelling "
                f"{total_waters} ordered waters; treating resolution as unrecorded rather than "
                "excluding the structure."
            )
            too_coarse = ""
        else:
            contradiction = _contradicts_its_waters(
                row["resolution_a"], row["site_waters"], spec.label
            )
            if contradiction:
                contradictions.append(contradiction)
            too_coarse = _too_coarse(row["resolution_a"], max_resolution_a)
        if i == reference and too_coarse:
            raise CrystalWatersError(
                f"The reference, {spec.label}, is {too_coarse}; its waters are not determined well enough "
                "to report others against. Choose a better-resolved structure as the reference.")
        if too_coarse:
            row["excluded"] = too_coarse
            continue
        xyz = np.array([w.position for w in found], dtype=float).reshape(-1, 3)
        if i != reference:
            transform, identity = pocket_superposition(model, ref_model, chain, ref_chain, ref_anchor.center)
            row["fit"] = _fit_row(transform, identity)
            if transform.rms > max_fit:
                row["excluded"] = (f"fit {transform.rms:.2f} A on {transform.atoms} {transform.scope} CA, "
                                   f"over the {max_fit:g} A limit")
                continue
            gap = _anchor_gap(transform.apply(anchor.heavy), ref_anchor.heavy)
            row["anchor_gap_a"] = round(gap, 2)
            if gap > MAX_ANCHOR_GAP_A:
                row["excluded"] = (
                    f"its {anchor.description} lies {gap:.1f} A from {specs[reference].label}'s "
                    f"{ref_anchor.description} once superposed: a different site, not the same pocket")
                continue
            xyz = transform.apply(xyz) if len(xyz) else xyz
        carried[i] = list(zip(found, xyz))
        included.append(i)

    if contradictions:
        warnings.extend([*contradictions, CONTRADICTION_ADVICE])

    if len(included) < 2:
        # The contradictions go into the message, not just the report: this
        # path raises, so one noticed above would otherwise be discarded in
        # the one case where it is the whole explanation.
        raise CrystalWatersError(
            f"No other structure can be compared with {specs[reference].label}'s pocket, so no water can "
            "be matched: " + "; ".join(f"{r['label']}: {r['excluded']}" for r in structures
                                       if r["excluded"])
            + (" " + " ".join(contradictions) + " " + CONTRADICTION_ADVICE
               if contradictions else ""))
    unknown = [structures[i]["label"] for i in included if structures[i]["resolution_a"] is None]
    if unknown and max_resolution_a is not None:
        warnings.append(f"No resolution is recorded for {', '.join(unknown)}, so the "
                        f"{max_resolution_a:g} A limit could not be checked for it.")
    for i in included:
        if not structures[i]["site_waters"]:
            res = structures[i]["resolution_a"]
            warnings.append(
                f"{structures[i]['label']} has no water modelled within {site_radius_a:g} A of its site"
                + (f" (resolution {res:.2f} A)" if res else "")
                + ". It can neither confirm nor deny a water, and with min_fraction 1.0 nothing can be kept.")

    of = len(included)
    clusters = sorted(cluster_waters(carried, reference, included, match_a),
                      key=lambda c: (-len(c.members), c.reference is None))
    group_by_index = {i: (specs[i].group or ("target" if i == reference else "counter")) for i in included}
    rows, keep = [], []
    diff_summary: dict[str, list[dict[str, Any]]] = {
        "shared": [],
        "target_unique": [],
        "counter_unique": [],
    }
    for index, c in enumerate(clusters):
        water_row = _water_row(index, c, of, ref_model, ref_chain, ref_anchor, min_fraction, max_b_factor)
        if mode == "differential":
            groups_present = sorted({group_by_index[s] for s in c.members})
            has_target = "target" in groups_present
            has_counter = "counter" in groups_present
            if has_target and has_counter:
                diff_class = "shared"
            elif has_target:
                diff_class = "target_unique"
            elif has_counter:
                diff_class = "counter_unique"
            else:
                diff_class = "other"
            water_row["groups_present"] = groups_present
            water_row["differential_class"] = diff_class
            if diff_class in diff_summary:
                diff_summary[diff_class].append({
                    "index": index,
                    "label": water_row["label"] or water_row["members"][0]["label"],
                    "bridging": water_row["bridging"],
                    "protein_partners": water_row["protein_partners"][:4],
                })
        rows.append(water_row)
        if water_row["kept"]:
            keep.append(c.reference.label)

    report = {
        "mode": mode,
        "reference": reference, "kept": len(keep), "considered": len(rows),
        "thresholds": {"match_a": match_a, "site_radius_a": site_radius_a, "min_fraction": min_fraction,
                       "max_fit_rms_a": max_fit, "max_b_factor": max_b_factor,
                       "max_resolution_a": max_resolution_a, "max_anchor_gap_a": MAX_ANCHOR_GAP_A},
        "structures": structures, "waters": rows, "warnings": warnings,
        "note": _note(rows, structures, included, of),
    }
    if mode == "differential":
        report["differential_summary"] = diff_summary
    return Outcome(report, ref_model, ref_chain, keep)


def _water_row(index: int, c: Cluster, of: int, ref_model: Any, ref_chain: str, ref_anchor: Anchor,
               min_fraction: float, max_b_factor: float | None) -> dict[str, Any]:
    seen = len(c.members)
    fraction = seen / of
    members = [{"structure": s, "label": w.label,
                "distance_a": round(float(np.linalg.norm(p - c.position)), 2), "b_factor": w.b_factor}
               for s, (w, p) in sorted(c.members.items())]
    b_values = [w.b_factor for w, _ in c.members.values() if w.b_factor is not None]
    b_factor = c.reference.b_factor if c.reference is not None else (
        round(float(np.mean(b_values)), 1) if b_values else None)
    ligand = [label for label, xyz in zip(ref_anchor.polar_labels, ref_anchor.polar)
              if float(np.linalg.norm(xyz - c.position)) <= PARTNER_A]
    protein = _partners(ref_model, ref_chain, c.position)
    if c.reference is None:
        kept, reason = False, "absent from the reference, so it cannot be written into its receptor"
    elif fraction + 1e-9 < min_fraction:
        kept, reason = False, f"seen in {seen} of {of} < {min_fraction:g}"
    elif max_b_factor is not None and b_factor is not None and b_factor > max_b_factor:
        kept, reason = False, f"B-factor {b_factor:.1f} > {max_b_factor:g}"
    else:
        kept, reason = True, "kept"
    return {
        "index": index, "label": c.reference.label if c.reference is not None else None,
        "center_a": [round(float(v), 3) for v in c.position],
        "seen_in": seen, "of": of, "fraction": round(fraction, 3), "members": members,
        "spread_a": max((m["distance_a"] for m in members), default=0.0),
        "protein_partners": protein, "ligand_partners": ligand, "bridging": bool(protein and ligand),
        "b_factor": b_factor, "kept": kept, "reason": reason,
    }


def _note(rows: list[dict], structures: list[dict], included: list[int], of: int) -> str:
    """Why nothing was kept, in the words that distinguish the two causes."""
    if any(r["kept"] for r in rows):
        return ""
    dry = [structures[i]["label"] for i in included if not structures[i]["site_waters"]]
    if dry:
        return (f"No water is modelled in the site of {', '.join(dry)}, so none can be seen in all "
                f"{of}. That is missing data, not evidence the pocket is dry.")
    if not rows:
        return "No structure has a water in the site."
    best = max(r["seen_in"] for r in rows)
    return (f"The structures' site waters do not agree: the best-shared water is seen in {best} of "
            f"{of}. Lower min_fraction to keep waters most of them share.")
