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

"""Arithmetic for "does this answer satisfy what the task asked for".

A brief that states numeric requirements -- move this property by at least so
much, hold that one within a tolerance, stay under this bound -- is checked by
arithmetic, and the agent can do that arithmetic before submitting rather than
after being scored. This module is that arithmetic, kept apart from any one tool
so the submission gate and anything else that wants to pre-check an answer agree
on what the words mean.

Three things here were learned from losing tasks, and each is a rule rather than
a convenience:

**A tolerance has a direction, and most directions are one-sided.** "Hold hERG
within 0.1 (increase tolerance)" permits any decrease at all: the check is
``value - baseline <= tolerance``. Read as a two-sided window it rejects
candidates for improving a property that was only to be preserved. Over
twenty-three lost lead-optimisation tasks, that misreading discarded a molecule
satisfying every stated requirement in six of them.

**A margin is normalised, so margins on different properties can be compared.**
Each verdict carries slack as a fraction of the threshold it was measured
against, which is what makes "pick the candidate whose worst margin is widest" a
computable instruction instead of a slogan.

**Numbers are rendered at six significant figures.** A property displayed at
three looked like it cleared a bound it missed by 0.0002, and the task was lost
on exactly that rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

# Hold-constant directions, and what each one actually checks.
HOLD_DIRECTIONS = ("increase", "decrease", "change")

# Objective directions. "minimize" means a lower value is the improvement.
OBJECTIVE_DIRECTIONS = ("minimize", "maximize")

# Unambiguous verbal aliases the model often writes when translating briefs
# like "decrease CYP3A4 by at least 0.1" into an objective criterion.
OBJECTIVE_DIRECTION_ALIASES: dict[str, str] = {
    "decrease": "minimize",
    "lower": "minimize",
    "down": "minimize",
    "reduce": "minimize",
    "increase": "maximize",
    "higher": "maximize",
    "raise": "maximize",
    "up": "maximize",
}

# Enough digits that a value cannot appear to clear a bound it misses. Three
# significant figures turned 0.348979 into 0.349, which read as an improvement
# of exactly 0.100 against a 0.1 threshold the grader scored as 0.0998.
_PRECISION = 6

# Normalising a bound needs a scale, and a bound of zero gives none. One is the
# honest fallback: it reports slack in the property's own units rather than
# inventing a ratio.
_MIN_SCALE = 1e-9


def _format(value: Any) -> str:
    """Render a number at full decision-making precision."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:.{_PRECISION}g}"


@dataclass(frozen=True)
class CriterionVerdict:
    """One requirement, evaluated.

    Attributes:
        name: The property or check, as the brief names it.
        passed: Whether the requirement is satisfied.
        detail: A rendered line stating the numbers behind the verdict.
        margin: Slack as a fraction of the threshold, negative when failing.
            None for a check with no numeric scale, such as a filter verdict.
        kind: Which rule was applied -- ``bound``, ``hold``, ``objective`` or
            ``check``.
    """

    name: str
    passed: bool
    detail: str
    margin: Optional[float]
    kind: str


def _scale(*candidates: Any) -> float:
    """A denominator for normalising slack, from the thresholds in play."""
    for candidate in candidates:
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            magnitude = abs(float(candidate))
            if magnitude > _MIN_SCALE:
                return magnitude
    return 1.0


def _number(entry: dict[str, Any], key: str) -> Optional[float]:
    """Read a numeric field, or None when it is absent or not a number."""
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _evaluate_hold(
    name: str, value: float, baseline: float, tolerance: float, direction: str
) -> CriterionVerdict:
    """A property that must stay near its baseline.

    The direction decides which way the tolerance is open, and getting this
    wrong in the permissive direction costs nothing while getting it wrong in
    the strict direction throws away working candidates.
    """
    delta = value - baseline
    if direction == "increase":
        slack = tolerance - delta
        rule = f"may rise at most {_format(tolerance)}"
    elif direction == "decrease":
        slack = tolerance + delta
        rule = f"may fall at most {_format(tolerance)}"
    else:
        slack = tolerance - abs(delta)
        rule = f"may move at most {_format(tolerance)} either way"

    passed = slack >= 0
    detail = (
        f"{name}: {_format(value)} vs baseline {_format(baseline)} "
        f"(delta {delta:+.{_PRECISION}g}), {rule} [{direction}]"
    )
    return CriterionVerdict(
        name=name,
        passed=passed,
        detail=detail,
        margin=slack / _scale(tolerance),
        kind="hold",
    )


def _evaluate_objective(
    name: str, value: float, baseline: float, threshold: float, direction: str
) -> CriterionVerdict:
    """A property that must move by at least a stated amount."""
    improvement = baseline - value if direction == "minimize" else value - baseline
    slack = improvement - threshold
    detail = (
        f"{name}: {_format(value)} vs baseline {_format(baseline)} "
        f"(improved {improvement:+.{_PRECISION}g}), needs {_format(threshold)} "
        f"[{direction}]"
    )
    return CriterionVerdict(
        name=name,
        passed=slack >= 0,
        detail=detail,
        margin=slack / _scale(threshold),
        kind="objective",
    )


def _evaluate_bound(
    name: str, value: float, minimum: Optional[float], maximum: Optional[float]
) -> CriterionVerdict:
    """A value that must sit inside a fixed range."""
    slacks: list[float] = []
    parts: list[str] = []
    if maximum is not None:
        slacks.append((maximum - value) / _scale(maximum, value))
        parts.append(f"<= {_format(maximum)}")
    if minimum is not None:
        slacks.append((value - minimum) / _scale(minimum, value))
        parts.append(f">= {_format(minimum)}")

    margin = min(slacks) if slacks else None
    detail = f"{name}: {_format(value)}, needs {' and '.join(parts)}"
    return CriterionVerdict(
        name=name,
        passed=margin is None or margin >= 0,
        detail=detail,
        margin=margin,
        kind="bound",
    )


def evaluate_criteria(
    criteria: list[Any],
) -> tuple[list[CriterionVerdict], list[str]]:
    """Evaluate every stated requirement against its measured value.

    Each criterion is a dict naming one requirement. Which rule applies is
    inferred from the fields present, so the caller writes what the brief says
    rather than classifying it:

    - ``{"name": "pains", "passed": true}`` -- a check already decided elsewhere.
    - ``{"name": "molecular_weight", "value": 379.4, "max": 600}`` -- a bound.
      ``min`` and ``max`` may appear together or alone.
    - ``{"name": "herg", "value": 0.45, "baseline": 0.4655, "tolerance": 0.1,
      "direction": "increase"}`` -- a property held near its baseline.
    - ``{"name": "cyp3a4", "value": 0.304, "baseline": 0.4153,
      "threshold": 0.1, "direction": "minimize"}`` -- an objective to move.

    Args:
        criteria: The requirements, as described above.

    Returns:
        ``(verdicts, problems)``. ``problems`` names criteria that could not be
        evaluated at all -- a missing value, an unknown direction, a dict with
        no rule in it. A caller must treat a non-empty ``problems`` as a refusal
        rather than a pass: a requirement that was not checked is not a
        requirement that was met.
    """
    verdicts: list[CriterionVerdict] = []
    problems: list[str] = []

    if not isinstance(criteria, list):
        return [], ["`criteria` must be a list of objects, one per requirement."]

    for index, entry in enumerate(criteria):
        label = f"criterion {index + 1}"
        if not isinstance(entry, dict):
            problems.append(f"{label} is not an object.")
            continue

        name = str(entry.get("name") or "").strip()
        if not name:
            problems.append(f"{label} has no `name`.")
            continue

        passed = entry.get("passed")
        if isinstance(passed, bool):
            verdicts.append(
                CriterionVerdict(
                    name=name,
                    passed=passed,
                    detail=f"{name}: {'pass' if passed else 'fail'} (reported)",
                    margin=None,
                    kind="check",
                )
            )
            continue

        value = _number(entry, "value")
        if value is None:
            problems.append(
                f"{name} has no numeric `value`, and no boolean `passed`. "
                f"Measure it on the molecule you are submitting, or drop the "
                f"criterion only if the task did not state it."
            )
            continue

        baseline = _number(entry, "baseline")
        tolerance = _number(entry, "tolerance")
        threshold = _number(entry, "threshold")
        minimum = _number(entry, "min")
        maximum = _number(entry, "max")
        direction = str(entry.get("direction") or "").strip().lower()

        if tolerance is not None and threshold is not None:
            problems.append(
                f"{name} names both `tolerance` and `threshold`. A property that "
                f"is both held and optimised is two requirements -- list it twice."
            )
            continue

        if tolerance is not None:
            if baseline is None:
                problems.append(f"{name} has a `tolerance` but no `baseline`.")
                continue
            if not direction:
                direction = "change"
            if direction not in HOLD_DIRECTIONS:
                problems.append(
                    f"{name} has direction {direction!r}; a tolerance takes one of "
                    f"{', '.join(HOLD_DIRECTIONS)}."
                )
                continue
            verdicts.append(
                _evaluate_hold(name, value, baseline, tolerance, direction)
            )
            continue

        if threshold is not None:
            if baseline is None:
                problems.append(f"{name} has a `threshold` but no `baseline`.")
                continue
            if not direction:
                direction = "minimize"
            direction = OBJECTIVE_DIRECTION_ALIASES.get(direction, direction)
            if direction not in OBJECTIVE_DIRECTIONS:
                problems.append(
                    f"{name} has direction {direction!r}; an objective takes one of "
                    f"{', '.join(OBJECTIVE_DIRECTIONS)}."
                )
                continue
            verdicts.append(
                _evaluate_objective(name, value, baseline, threshold, direction)
            )
            continue

        if minimum is None and maximum is None:
            problems.append(
                f"{name} states a value but no requirement. Add `min`/`max` for a "
                f"bound, `baseline` and `tolerance` for a held property, or "
                f"`baseline` and `threshold` for an objective."
            )
            continue

        verdicts.append(_evaluate_bound(name, value, minimum, maximum))

    return verdicts, problems


def failures(verdicts: list[CriterionVerdict]) -> list[CriterionVerdict]:
    """The requirements that are not satisfied, worst first."""
    failed = [verdict for verdict in verdicts if not verdict.passed]
    return sorted(
        failed,
        key=lambda verdict: verdict.margin if verdict.margin is not None else 0.0,
    )


def narrowest(verdicts: list[CriterionVerdict]) -> Optional[CriterionVerdict]:
    """The satisfied requirement with the least room to spare.

    This is the one a disagreement between two models will take away first, so
    it is the number worth reporting when an answer passes everything.
    """
    scored = [
        verdict
        for verdict in verdicts
        if verdict.passed and verdict.margin is not None
    ]
    if not scored:
        return None
    return min(scored, key=lambda verdict: verdict.margin)


def render(verdicts: list[CriterionVerdict]) -> str:
    """Render every verdict as a block, failures marked."""
    lines = []
    for verdict in verdicts:
        mark = "ok  " if verdict.passed else "FAIL"
        margin = (
            f"  (margin {verdict.margin:+.3g} of threshold)"
            if verdict.margin is not None
            else ""
        )
        lines.append(f"  [{mark}] {verdict.detail}{margin}")
    return "\n".join(lines)
