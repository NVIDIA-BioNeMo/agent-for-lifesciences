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

"""Multi-parameter lead-optimisation criteria evaluation and SA scorer."""

import os
import sys
from typing import Any, Optional

from .errors import AevomError
from .smiles_diag import _looks_like_reference, diagnose_smiles

_sascorer: Any = None
_sascorer_loaded = False


def _load_sascorer() -> Any:
    """Import RDKit's contributed synthetic accessibility scorer, or None.

    Kept at module scope so the fingerprint database it unpickles on first use
    is paid for once per worker rather than once per call.
    """
    global _sascorer, _sascorer_loaded
    if _sascorer_loaded:
        return _sascorer

    _sascorer_loaded = True
    try:
        from rdkit.Chem import RDConfig

        contrib = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if contrib not in sys.path:
            sys.path.append(contrib)
        import sascorer  # type: ignore[import-not-found]

        _sascorer = sascorer
    except Exception:
        _sascorer = None
    return _sascorer


def _resolve_sascorer() -> Any:
    """Resolve ``_load_sascorer``, respecting monkeypatches on ``app.aevom_client``."""
    facade = sys.modules.get("app.aevom_client")
    loader = getattr(facade, "_load_sascorer", _load_sascorer) if facade is not None else _load_sascorer
    return loader()


def _resolve_get_client() -> Any:
    """Resolve ``get_client``, respecting monkeypatches on ``app.aevom_client``."""
    facade = sys.modules.get("app.aevom_client")
    if facade is not None and hasattr(facade, "get_client"):
        return facade.get_client()
    from . import get_client

    return get_client()


# Properties this module can measure itself, so a criterion naming one of them
# needs no `value`. Keys are what a brief calls them; the values name the RDKit
# descriptor used. Similarity needs a reference molecule and is handled apart.
_COMPUTABLE_PROPERTIES = {
    "molecular_weight": "molecular_weight",
    "mw": "molecular_weight",
    "logp": "logp",
    "tpsa": "tpsa",
    "hbd": "hbd",
    "h_bond_donors": "hbd",
    "hydrogen_bond_donors": "hbd",
    "hba": "hba",
    "h_bond_acceptors": "hba",
    "hydrogen_bond_acceptors": "hba",
    "rotatable_bonds": "rotatable_bonds",
    "rotb": "rotatable_bonds",
    "formal_charge": "formal_charge",
    "charge": "formal_charge",
    "sa_score": "sa_score",
    "sa": "sa_score",
    "tanimoto": "tanimoto",
    "tanimoto_similarity": "tanimoto",
    "similarity": "tanimoto",
}

# Filter catalogues a criterion can name as a pass/fail check.
_FILTER_CATALOGUES = ("pains", "brenk", "nih")

# Hold-constant directions and objective directions, as a grader reads them.
_HOLD_DIRECTIONS = ("increase", "decrease", "change")
_OBJECTIVE_DIRECTIONS = ("minimize", "maximize")

# Six significant figures, because the subtraction done with these numbers is
# compared against a threshold: 0.348979 rounded to three figures reads as an
# improvement of exactly 0.100 against a 0.1 bar it actually misses.
_CRITERION_PRECISION = 6


def _criterion_number(entry: dict, key: str) -> Optional[float]:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _criterion_scale(*candidates: Any) -> float:
    for candidate in candidates:
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            magnitude = abs(float(candidate))
            if magnitude > 1e-9:
                return magnitude
    return 1.0


def _format_criterion(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:.{_CRITERION_PRECISION}g}"


def _measure_property(mol: Any, name: str, reference: Any) -> Optional[float]:
    """Compute one RDKit-measurable property, or None if it needs more input."""
    from rdkit import Chem
    from rdkit.Chem import (
        AllChem,
        Crippen,
        DataStructs,
        Descriptors,
        Lipinski,
        rdMolDescriptors,
    )

    if name == "molecular_weight":
        return float(Descriptors.MolWt(mol))
    if name == "logp":
        return float(Crippen.MolLogP(mol))
    if name == "tpsa":
        return float(rdMolDescriptors.CalcTPSA(mol))
    if name == "hbd":
        return float(Lipinski.NumHDonors(mol))
    if name == "hba":
        return float(Lipinski.NumHAcceptors(mol))
    if name == "rotatable_bonds":
        return float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    if name == "formal_charge":
        return float(Chem.GetFormalCharge(mol))
    if name == "sa_score":
        scorer = _resolve_sascorer()
        return None if scorer is None else float(scorer.calculateScore(mol))
    if name == "tanimoto":
        if reference is None:
            return None
        left = AllChem.GetMorganFingerprintAsBitVect(reference, 2, 2048)
        right = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        return float(DataStructs.TanimotoSimilarity(left, right))
    return None


def _filter_verdict(mol: Any, catalogue: str) -> Optional[bool]:
    """Whether a molecule clears one alert catalogue, or None if unavailable."""
    from rdkit.Chem import FilterCatalog

    params = FilterCatalog.FilterCatalogParams()
    wanted = {
        "pains": FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS,
        "brenk": FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK,
        "nih": FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH,
    }.get(catalogue)
    if wanted is None:
        return None
    params.AddCatalog(wanted)
    return not FilterCatalog.FilterCatalog(params).HasMatch(mol)


def check_criteria(
    mol_or_smiles: Any,
    criteria: list,
    reference: Any = None,
) -> dict:
    """Check one molecule against the requirements a brief states.

    A brief sets bounds, tolerances and thresholds, and whether an answer
    satisfies them is arithmetic -- the same arithmetic ``submit_artifact``
    runs, implemented here so a screen can apply it to hundreds of molecules
    before any of them reaches an oracle call.

    Two rules in that arithmetic are worth stating, because getting either
    wrong has cost whole tasks:

    **A tolerance has a direction.** "Hold hERG within 0.1 (increase
    tolerance)" permits any decrease at all -- the check is
    ``value - baseline <= tolerance``. Read as a two-sided window it rejects
    candidates for improving a property that only had to be preserved; over
    twenty-three lost lead-optimisation tasks that misreading discarded a
    molecule satisfying every stated requirement in six of them.

    **A margin is what decides between candidates.** Each verdict reports slack
    as a fraction of its own threshold, so margins on different properties are
    comparable, and ``narrowest`` names the one with least room. The candidate
    to submit is the one whose worst margin is widest -- not the one that leads
    on any single property.

    Properties this can measure itself need no ``value``: molecular_weight,
    logp, tpsa, hbd, hba, rotatable_bonds, formal_charge, sa_score, and
    tanimoto (given ``reference``). So do the alert catalogues pains, brenk and
    nih, named as a bare criterion. Anything an oracle measured -- an ADMET
    property, a predicted affinity -- is passed in as ``value``.

    Args:
        mol_or_smiles: The molecule to check, as an RDKit Mol or SMILES.
        criteria: One dict per requirement. Which rule applies is inferred from
            the fields present:

            - ``{"name": "molecular_weight", "max": 600}`` -- a bound; ``min``
              and ``max`` may appear together or alone.
            - ``{"name": "herg", "value": 0.45, "baseline": 0.4655,
              "tolerance": 0.1, "direction": "increase"}`` -- held property.
            - ``{"name": "cyp3a4", "value": 0.30, "baseline": 0.4153,
              "threshold": 0.1, "direction": "minimize"}`` -- objective.
            - ``{"name": "pains"}`` -- a filter this computes.
            - ``{"name": "boltz_probability", "value": 0.74, "min": 0.7}`` --
              anything an oracle measured, including the predicted ones, which
              are scored like everything else.
        reference: The molecule a similarity floor is measured against, as a
            Mol, a SMILES string, or -- best -- the stored reference the task
            gave you (``"sdf_fd4239b4"``), which is read from the file.

    Returns:
        A dict with ``passed``, ``failures`` (names), ``narrowest`` (the
        tightest passing margin), ``verdicts`` (one per requirement), a
        printable ``report``, and ``problems`` for criteria that could not be
        evaluated. A non-empty ``problems`` means something went unchecked, so
        it is not a pass.

    Raises:
        AevomError: If the molecule or the reference is not a valid molecule.
    """
    try:
        from rdkit import Chem
    except ImportError:
        raise AevomError("RDKit is not available in this environment")

    def as_mol(value: Any, label: str) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            if _looks_like_reference(value):
                client = _resolve_get_client()
                if client is not None:
                    value = client.reference_smiles(value)
            mol = Chem.MolFromSmiles(value)
            if mol is None:
                raise AevomError(
                    f"Invalid {label} SMILES: {value!r}. {diagnose_smiles(value)}"
                )
            return mol
        return value

    mol = as_mol(mol_or_smiles, "molecule")
    if mol is None:
        raise AevomError("Cannot check None against criteria")
    reference_mol = as_mol(reference, "reference")

    if not isinstance(criteria, list):
        raise AevomError("`criteria` must be a list of dicts, one per requirement")

    verdicts: list[dict] = []
    problems: list[str] = []

    for index, entry in enumerate(criteria):
        if not isinstance(entry, dict):
            problems.append(f"criterion {index + 1} is not a dict")
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            problems.append(f"criterion {index + 1} has no 'name'")
            continue

        lowered = name.lower()
        passed = entry.get("passed")
        value = _criterion_number(entry, "value")

        if value is None and not isinstance(passed, bool):
            if lowered in _FILTER_CATALOGUES:
                try:
                    passed = _filter_verdict(mol, lowered)
                except Exception as error:  # noqa: BLE001 - reported, not raised
                    problems.append(f"{name} could not be evaluated: {error}")
                    continue
                if passed is None:
                    problems.append(f"{name} is not an available catalogue")
                    continue
            else:
                descriptor = _COMPUTABLE_PROPERTIES.get(lowered)
                if descriptor is not None:
                    try:
                        value = _measure_property(mol, descriptor, reference_mol)
                    except Exception as error:  # noqa: BLE001 - reported, not raised
                        problems.append(f"{name} could not be measured: {error}")
                        continue
                    if value is None and descriptor == "tanimoto":
                        problems.append(
                            f"{name} needs a reference molecule: pass "
                            f"reference=<the molecule from the task's file>"
                        )
                        continue
                    if value is None:
                        problems.append(f"{name} could not be measured")
                        continue

        if isinstance(passed, bool):
            verdicts.append(
                {
                    "name": name,
                    "passed": passed,
                    "value": None,
                    "margin": None,
                    "kind": "check",
                    "detail": f"{name}: {'pass' if passed else 'fail'}",
                }
            )
            continue

        if value is None:
            problems.append(
                f"{name} has no numeric 'value' and is not something this can "
                f"measure. Pass the value an oracle gave for it."
            )
            continue

        baseline = _criterion_number(entry, "baseline")
        tolerance = _criterion_number(entry, "tolerance")
        threshold = _criterion_number(entry, "threshold")
        minimum = _criterion_number(entry, "min")
        maximum = _criterion_number(entry, "max")
        direction = str(entry.get("direction") or "").strip().lower()

        if tolerance is not None and threshold is not None:
            problems.append(
                f"{name} names both 'tolerance' and 'threshold'. A property "
                f"that is both held and optimised is two requirements."
            )
            continue

        if tolerance is not None:
            if baseline is None:
                problems.append(f"{name} has a 'tolerance' but no 'baseline'")
                continue
            direction = direction or "change"
            if direction not in _HOLD_DIRECTIONS:
                problems.append(
                    f"{name} has direction {direction!r}; a tolerance takes "
                    f"{', '.join(_HOLD_DIRECTIONS)}"
                )
                continue
            delta = value - baseline
            if direction == "increase":
                slack = tolerance - delta
                rule = f"may rise at most {_format_criterion(tolerance)}"
            elif direction == "decrease":
                slack = tolerance + delta
                rule = f"may fall at most {_format_criterion(tolerance)}"
            else:
                slack = tolerance - abs(delta)
                rule = f"may move at most {_format_criterion(tolerance)} either way"
            verdicts.append(
                {
                    "name": name,
                    "passed": slack >= 0,
                    "value": value,
                    "margin": slack / _criterion_scale(tolerance),
                    "kind": "hold",
                    "detail": (
                        f"{name}: {_format_criterion(value)} vs baseline "
                        f"{_format_criterion(baseline)} "
                        f"(delta {delta:+.{_CRITERION_PRECISION}g}), {rule} "
                        f"[{direction}]"
                    ),
                }
            )
            continue

        if threshold is not None:
            if baseline is None:
                problems.append(f"{name} has a 'threshold' but no 'baseline'")
                continue
            direction = direction or "minimize"
            if direction not in _OBJECTIVE_DIRECTIONS:
                problems.append(
                    f"{name} has direction {direction!r}; an objective takes "
                    f"{', '.join(_OBJECTIVE_DIRECTIONS)}"
                )
                continue
            improvement = (
                baseline - value if direction == "minimize" else value - baseline
            )
            slack = improvement - threshold
            verdicts.append(
                {
                    "name": name,
                    "passed": slack >= 0,
                    "value": value,
                    "margin": slack / _criterion_scale(threshold),
                    "kind": "objective",
                    "detail": (
                        f"{name}: {_format_criterion(value)} vs baseline "
                        f"{_format_criterion(baseline)} (improved "
                        f"{improvement:+.{_CRITERION_PRECISION}g}), needs "
                        f"{_format_criterion(threshold)} [{direction}]"
                    ),
                }
            )
            continue

        if minimum is None and maximum is None:
            problems.append(
                f"{name} states no requirement. Add min/max for a bound, "
                f"baseline and tolerance to hold it, or baseline and threshold "
                f"to move it."
            )
            continue

        slacks, parts = [], []
        if maximum is not None:
            slacks.append((maximum - value) / _criterion_scale(maximum, value))
            parts.append(f"<= {_format_criterion(maximum)}")
        if minimum is not None:
            slacks.append((value - minimum) / _criterion_scale(minimum, value))
            parts.append(f">= {_format_criterion(minimum)}")
        margin = min(slacks)
        verdicts.append(
            {
                "name": name,
                "passed": margin >= 0,
                "value": value,
                "margin": margin,
                "kind": "bound",
                "detail": (
                    f"{name}: {_format_criterion(value)}, needs "
                    f"{' and '.join(parts)}"
                ),
            }
        )

    failures = [v["name"] for v in verdicts if not v["passed"]]
    scored = [v for v in verdicts if v["passed"] and v["margin"] is not None]
    tightest = min(scored, key=lambda v: v["margin"]) if scored else None

    report_lines = []
    for verdict in verdicts:
        mark = "ok  " if verdict["passed"] else "FAIL"
        margin = (
            f"  (margin {verdict['margin']:+.3g})"
            if verdict["margin"] is not None
            else ""
        )
        report_lines.append(f"[{mark}] {verdict['detail']}{margin}")
    for problem in problems:
        report_lines.append(f"[????] {problem}")

    return {
        "smiles": Chem.MolToSmiles(mol),
        "passed": not failures and not problems,
        "failures": failures,
        "narrowest": (
            {"name": tightest["name"], "margin": tightest["margin"]}
            if tightest
            else None
        ),
        "verdicts": verdicts,
        "problems": problems,
        "report": "\n".join(report_lines),
    }
