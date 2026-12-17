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

"""Folding interaction fingerprints across several structures, and comparing two.

A single predicted pose is one sample from a stochastic process. Boltz-2 emits
ten diffusion samples and Vina emits nine modes, and the interactions those
poses agree on are evidence about the binding mode, while the ones that appear
once are evidence about the sampler. Reporting a single pose's fingerprint as
"the interactions" conflates the two.

So the fold is deliberately simple and the discarded half is kept: an interaction
present in 9 of 10 poses and one present in 2 of 10 are both worth seeing, and
which side of the threshold each lands on is the answer.

``compare`` answers the other question: does *this* binding mode match a target
one. It is a set similarity, because a binding mode is a set of contacts and
nothing orders them -- which has a consequence worth putting in the output rather
than leaving to be inferred, because it is not what a chemist expects.

Write the Jaccard as ``k / (k + d)``: ``k`` contacts shared, ``d`` the size of
the symmetric difference. A contact the target makes and the candidate does not
costs twice over, once off ``k`` and once onto ``d``. A contact the candidate
makes and the target does not costs once, onto ``d`` alone -- **but it still
costs**, and that is the counter-intuitive half. Reaching further into the
pocket than the reference does lowers the score. Changing which class a contact
belongs to on one residue is the most expensive single move available, being a
miss and an extra at once.

Real fingerprints are small -- across the 52 SMDD-Bench scaffold-hopping targets
the median is eight contacts and the smallest is three -- so none of this is
marginal. At eight contacts against a 0.75 bar a candidate may miss one, or add
two, and not both.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Optional

# Half the poses. Low enough to keep an interaction that a sampler only finds in
# the better-scoring half, high enough that a single pose cannot assert one.
DEFAULT_THRESHOLD = 0.5

# Above this many structures the threshold is raised: with ten samples, half is
# low enough that a minority mode contributes contacts the majority does not
# make, which inflates the set. Any comparison then pays for them twice, once as
# an extra and once in the union.
LARGE_ENSEMBLE = 8
LARGE_ENSEMBLE_THRESHOLD = 0.6

# Ensemble size at which a comparison is the same construction a grader using
# ten diffusion samples at a 60% consensus would compute. Below it the number
# is a different quantity, not a noisy version of the same one, and the
# difference is large in both directions:
#
#   - Substituting a single-pose *reference* for its ten-sample consensus, over
#     the 52 SMDD-Bench witnesses, shifts the score by a median -0.075 and flips
#     the verdict against a 0.75 bar on 25 of them -- all 25 in the pessimistic
#     direction, telling a molecule that genuinely passes that it failed.
#   - Substituting single poses on *both* sides can run wildly the other way. In
#     `results/t3-dev-r2` the agent read 1.000 on `smdd_003_4S0V_0` -- six of six
#     contacts, folded from one structure at a 50% consensus -- and was graded
#     0.429.
#
# So a comparison below this size is reported with the caveat attached rather
# than as a bare number.
GRADED_ENSEMBLE = 10

# Cap on the reported below-threshold list. It exists to show what was
# stochastic, not to enumerate every fleeting contact in a large ensemble.
MAX_MINORITY_REPORTED = 40


def default_threshold(total: int) -> float:
    """The consensus threshold to use for an ensemble of ``total`` structures.

    Scales with the ensemble because "most poses" means something different at
    three samples than at ten. At three, ``>= 0.5`` is 2 of 3 and there is no
    finer setting available; at ten it admits a contact five samples disagree
    with, and in a comparison every admitted contact widens the union.
    """
    return LARGE_ENSEMBLE_THRESHOLD if total >= LARGE_ENSEMBLE else DEFAULT_THRESHOLD


@dataclass
class ConsensusEntry:
    """One interaction and how many structures showed it."""

    key: str
    chain: str
    residue_number: int
    residue_name: str
    family: str
    count: int
    total: int
    sources: list[str] = field(default_factory=list)
    ligand_point: Optional[list[float]] = None
    point_spread: Optional[float] = None

    @property
    def fraction(self) -> float:
        return round(self.count / self.total, 3) if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "chain": self.chain,
            "residue_number": self.residue_number,
            "residue_name": self.residue_name,
            "family": self.family,
            "count": self.count,
            "total": self.total,
            "fraction": self.fraction,
            "sources": self.sources,
            "ligand_point": self.ligand_point,
            "point_spread": self.point_spread,
        }


@dataclass
class Consensus:
    """The fold over a set of fingerprints."""

    total: int
    threshold: float
    conserved: list[ConsensusEntry] = field(default_factory=list)
    variable: list[ConsensusEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_structures": self.total,
            "threshold": self.threshold,
            "conserved": [entry.to_dict() for entry in self.conserved],
            "variable": [
                entry.to_dict() for entry in self.variable[:MAX_MINORITY_REPORTED]
            ],
            "num_variable": len(self.variable),
        }

    def residues(self) -> list[dict[str, Any]]:
        """Conserved interactions grouped by residue, most frequent first."""
        grouped: dict[tuple[str, int, str], dict[str, Any]] = {}
        for entry in self.conserved:
            key = (entry.chain, entry.residue_number, entry.residue_name)
            record = grouped.setdefault(
                key,
                {
                    "chain": entry.chain,
                    "residue_number": entry.residue_number,
                    "residue_name": entry.residue_name,
                    "families": [],
                    "min_fraction": 1.0,
                },
            )
            record["families"].append(entry.family)
            record["min_fraction"] = min(record["min_fraction"], entry.fraction)
        for record in grouped.values():
            record["families"] = sorted(record["families"])
        return sorted(
            grouped.values(),
            key=lambda record: (-record["min_fraction"], record["residue_number"]),
        )


def _parse(key: str) -> Optional[tuple[str, int, str, str]]:
    """Split a fingerprint key back into its parts.

    Accepts both vocabularies: ``chain:resnum:resname:family`` from
    ``Interaction.key``, and ``chain:resnum:class`` from
    ``Interaction.class_key``, which carries no residue name because the
    receptor supplies it.
    """
    parts = key.split(":")
    if len(parts) == 4:
        chain, number, name, family = parts
    elif len(parts) == 3:
        chain, number, family = parts
        name = ""
    else:
        return None
    try:
        return chain, int(number), name, family
    except ValueError:
        return None


def _fold_point(
    points: list[list[float]],
) -> tuple[Optional[list[float]], Optional[float]]:
    """Average a contact's position over the poses that made it, with a spread.

    The spread is the mean distance from that average, and it is the number that
    says whether the average means anything. A contact the ensemble places
    within half an angstrom every time is a target worth aiming a group at; one
    scattered over three angstroms is the same residue engaged in several
    different ways, and aiming at its centroid aims at nothing.
    """
    if not points:
        return None, None
    count = len(points)
    centre = [round(sum(p[axis] for p in points) / count, 3) for axis in range(3)]
    spread = sum(
        math.dist(point, centre) for point in points
    ) / count
    return centre, round(spread, 3)


def fold(
    fingerprints: dict[str, list[str]],
    threshold: float = DEFAULT_THRESHOLD,
    points: Optional[dict[str, dict[str, list[float]]]] = None,
) -> Consensus:
    """Count each interaction across structures and split on the threshold.

    Args:
        fingerprints: Structure name to its list of interaction keys. A
            structure with no interactions still counts toward the total --
            dropping it would inflate every fraction.
        threshold: Minimum fraction of structures for an interaction to be
            called conserved.
        points: Structure name to its ``contact_points`` map. When given, each
            entry carries the mean position over the structures that made that
            contact -- not over the whole ensemble, since a pose that never made
            the contact has no opinion about where it is.

    Returns:
        A Consensus with conserved and variable interactions, each ordered by
        frequency and then residue number.
    """
    total = len(fingerprints)
    counts: dict[str, list[str]] = {}
    for name, keys in fingerprints.items():
        # De-duplicate within a structure: two hydrophobic contacts to the same
        # residue are one fact about the pose, not two votes.
        for key in set(keys):
            counts.setdefault(key, []).append(name)

    conserved: list[ConsensusEntry] = []
    variable: list[ConsensusEntry] = []

    for key, sources in counts.items():
        parsed = _parse(key)
        if parsed is None:
            continue
        chain, number, name, family = parsed
        centre, spread = _fold_point(
            [
                point
                for source in sources
                if (point := (points or {}).get(source, {}).get(key)) is not None
            ]
        )
        entry = ConsensusEntry(
            key=key,
            chain=chain,
            residue_number=number,
            residue_name=name,
            family=family,
            count=len(sources),
            total=total,
            sources=sorted(sources),
            ligand_point=centre,
            point_spread=spread,
        )
        if total and entry.fraction >= threshold:
            conserved.append(entry)
        else:
            variable.append(entry)

    def order(entry: ConsensusEntry) -> tuple[float, int, str]:
        return (-entry.fraction, entry.residue_number, entry.family)

    conserved.sort(key=order)
    variable.sort(key=order)

    return Consensus(
        total=total,
        threshold=threshold,
        conserved=conserved,
        variable=variable,
    )


def _sort_keys(keys: set[str]) -> list[str]:
    """Order keys by residue number, falling back to the raw string."""

    def position(key: str) -> tuple[int, str]:
        parsed = _parse(key)
        return (parsed[1] if parsed else 1 << 30, key)

    return sorted(keys, key=position)


def mismatch_budget(size: int, bar: float) -> dict[str, int]:
    """How much disagreement a target of ``size`` contacts affords above ``bar``.

    Two numbers rather than one, because misses and extras are not interchangeable
    and the fixes differ. ``max_missing`` is how many target contacts may be
    absent if the candidate adds nothing of its own; ``max_extra`` is how many it
    may add if it misses nothing. They trade against each other, and spending
    from both at once is what a class swap does.

    Stated at all because the answer is far smaller than a reader expects: at a
    0.75 bar a three-contact target affords no extras whatsoever.
    """

    def clears(missing: int, extra: int) -> bool:
        shared = size - missing
        union = shared + missing + extra
        return bool(union) and shared / union > bar

    return {
        "max_missing": max((m for m in range(size + 1) if clears(m, 0)), default=0),
        "max_extra": max((e for e in range(size + 1) if clears(0, e)), default=0),
    }


@dataclass
class Comparison:
    """How one fingerprint stands against a target one."""

    similarity: float
    shared: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    target_size: int = 0
    candidate_size: int = 0
    target_points: dict[str, list[float]] = field(default_factory=dict)
    candidate_structures: int = 0
    reference_structures: int = 0

    @property
    def graded_comparable(self) -> bool:
        """Whether both sides were folded over a grader-sized ensemble."""
        return (
            self.candidate_structures >= GRADED_ENSEMBLE
            and self.reference_structures >= GRADED_ENSEMBLE
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "similarity": self.similarity,
            "candidate_structures": self.candidate_structures,
            "reference_structures": self.reference_structures,
            "graded_ensemble": GRADED_ENSEMBLE,
            "graded_comparable": self.graded_comparable,
            "shared": self.shared,
            "missing": self.missing,
            "extra": self.extra,
            "target_size": self.target_size,
            "candidate_size": self.candidate_size,
            "num_shared": len(self.shared),
            "num_missing": len(self.missing),
            "num_extra": len(self.extra),
            "target_points": self.target_points,
        }


def compare(
    candidate: list[str] | set[str],
    target: list[str] | set[str],
    target_points: Optional[dict[str, list[float]]] = None,
    candidate_structures: int = 0,
    reference_structures: int = 0,
) -> Comparison:
    """Jaccard index of two fingerprints, with what each side holds alone.

    Returns the misses and the extras separately even though the score does not
    distinguish them. They are the same cost and different fixes: a miss needs a
    group that reaches that residue, an extra needs one removed or shortened.

    ``target_points`` turns each miss from a name into a place. Knowing that
    ``A:84:hbond`` is absent says which residue to engage; knowing the target
    put an atom at (12.4, -3.1, 8.9) says where to put one, which is the form
    the problem is actually in.

    The two structure counts decide whether this is the number a grader folding
    ten samples would compute, or a different quantity wearing the same name.
    They are reported rather than enforced: a one-pose comparison is still worth
    having early, it just must not be mistaken for the graded one.
    """
    left, right = set(candidate), set(target)
    shared = left & right
    union = left | right
    return Comparison(
        similarity=round(len(shared) / len(union), 4) if union else 0.0,
        shared=_sort_keys(shared),
        missing=_sort_keys(right - left),
        extra=_sort_keys(left - right),
        target_size=len(right),
        candidate_size=len(left),
        target_points={
            key: point
            for key, point in (target_points or {}).items()
            if key in right
        },
        candidate_structures=candidate_structures,
        reference_structures=reference_structures,
    )
