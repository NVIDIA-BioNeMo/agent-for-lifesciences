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

"""Let the agent say which artifact is its answer.

Without this, anything reading a finished session has to guess the deliverable
-- take the newest artifact of a plausible type, or parse it out of the final
assistant message. Both guesses are wrong in the cases that matter most: a
session that enumerated forty analogues and picked one, or a session whose
closing paragraph discusses three candidates and commits to the second.

The claim is stored as a small JSON artifact in the same session-scoped store
as everything else (see :mod:`api.artifacts.submissions`), so it is readable
through ``GET /api/session/{id}/submissions``, through the ordinary artifact
list, and by the training resource server, which shares this storage layer.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from api import criteria as criteria_rules
from api.artifacts.infer import infer_data_type
from api.artifacts.submissions import (
    build_submission_metadata,
    build_submission_record,
)
from api.storage import InvalidReferenceError

from . import budget
from .base import BaseTool, DataIOCategory, ToolResult, ToolType

logger = logging.getLogger(__name__)

# An answer written inline is a SMARTS pattern, a residue list or a short JSON
# object. Anything larger is already an artifact, or should be produced by a
# tool that stores one.
MAX_INLINE_CHARS = 100_000


class SubmitArtifactTool(BaseTool):
    """Designate a stored artifact -- or a short inline answer -- as the deliverable.

    Data Flow:
        Input: an existing reference, or literal content to store first
        Output: Stores a submission record, returns confirmation text
    """

    @property
    def name(self) -> str:
        return "submit_artifact"

    @property
    def tool_type(self) -> ToolType:
        return ToolType.LOCAL

    @property
    def data_io_category(self) -> DataIOCategory:
        return DataIOCategory.BOTH

    @property
    def summary_template(self) -> str:
        return "Submitting the final answer..."

    def format_summary(self, arguments: dict) -> str:
        ref = arguments.get("artifact_ref")
        if ref:
            return f"Submitting {ref} as the final answer..."
        return "Submitting the final answer..."

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "submit_artifact",
                "description": (
                    "Mark one artifact as your final answer to the current "
                    "task. Call this once you have settled on a deliverable -- "
                    "the chosen molecule, the predicted structure, the answer "
                    "document -- so that whoever reads this session knows "
                    "which of the artifacts you produced is the answer, rather "
                    "than having to guess from the most recent one.\n\n"
                    "Pass 'artifact_ref' for something already stored (a "
                    "molecule from generate_3d_coordinates, a complex from "
                    "boltz2). For a SMILES string deliverable, prefer passing "
                    "'content' directly with data_type='smiles' rather than "
                    "reusing an older 'smiles_*' reference. For other short "
                    "answers -- a SMARTS pattern, a list of interaction "
                    "residues, a small JSON object -- pass 'content' and it "
                    "will be stored for you.\n\n"
                    "Submitting again replaces the answer, so a later call "
                    "wins if you change your mind. Explain your choice in "
                    "'notes': it is recorded alongside the answer.\n\n"
                    "When the task states numeric requirements, pass them in "
                    "'criteria' with the values you measured on the exact thing "
                    "you are submitting. They are checked here, with the "
                    "arithmetic the task's own scorer uses, and a submission "
                    "that misses one is refused while you still have oracle "
                    "budget to find a better molecule. Measuring the answer and "
                    "submitting it anyway is the most common way a good run is "
                    "lost: in a measured sample of twenty-three failures, "
                    "thirteen had printed the failing number before "
                    "submitting.\n\n"
                    "Check the exact thing being submitted, not the one you "
                    "evaluated three steps ago. Use molecule_gates if you have "
                    "it, or RDKit in python_execute if you do not: Descriptors "
                    "and FilterCatalog cover molecular properties and the "
                    "PAINS/Brenk alerts, and DataStructs.TanimotoSimilarity "
                    "over Morgan fingerprints covers similarity to a parent.\n\n"
                    "If the task is judged on something you can predict -- a "
                    "binding affinity, a docked pose, a property -- run that "
                    "prediction on the answer itself. Spending a whole "
                    "prediction budget on candidates and then submitting an "
                    "untested one leaves you with no evidence about the only "
                    "molecule that is graded. Keep a call in reserve for the "
                    "answer, and if the budget is gone, submit the best "
                    "molecule you actually measured rather than a better-looking "
                    "one you did not."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "artifact_ref": {
                            "type": "string",
                            "description": (
                                "Reference to the artifact that is your answer, "
                                "e.g. 'sdf_a1b2c3d4'. Omit only when passing "
                                "'content' instead."
                            ),
                        },
                        "content": {
                            "type": "string",
                            "description": (
                                "Literal answer text, for answers that are not "
                                "already stored. Ignored when 'artifact_ref' "
                                "is given."
                            ),
                        },
                        "data_type": {
                            "type": "string",
                            "description": (
                                "Storage type for inline 'content' ('json', "
                                "'smiles', 'text', ...). Inferred from the "
                                "content when omitted."
                            ),
                        },
                        "label": {
                            "type": "string",
                            "description": (
                                "Short name for the deliverable, e.g. "
                                "'optimized analogue 12'."
                            ),
                        },
                        "notes": {
                            "type": "string",
                            "description": (
                                "Why this is the answer -- which constraints it "
                                "satisfies, what it was chosen over."
                            ),
                        },
                        "criteria": {
                            "type": "array",
                            "description": (
                                "The task's stated requirements, each with the "
                                "value you measured on this answer. Which rule "
                                "applies is inferred from the fields you give, "
                                "so write what the task says:\n"
                                "- bound: {name, value, max} and/or {min}\n"
                                "- held property: {name, value, baseline, "
                                "tolerance, direction: increase|decrease|change}"
                                " -- 'increase' permits any decrease, 'decrease' "
                                "permits any increase, only 'change' is a "
                                "two-sided window\n"
                                "- objective: {name, value, baseline, threshold, "
                                "direction: minimize|maximize}\n"
                                "- already-decided check: {name, passed}\n"
                                "Include the predicted ones too: a binding "
                                "probability or affinity the task puts a bound "
                                "on is scored like everything else. So is an "
                                "interaction similarity -- if the task asks the "
                                "answer to reproduce a reference's binding "
                                "interactions, pass "
                                "{name: 'interaction_similarity', value, min} "
                                "with the number plip_interactions returned."
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "value": {"type": "number"},
                                    "passed": {"type": "boolean"},
                                    "baseline": {"type": "number"},
                                    "tolerance": {"type": "number"},
                                    "threshold": {"type": "number"},
                                    "direction": {"type": "string"},
                                    "min": {"type": "number"},
                                    "max": {"type": "number"},
                                },
                                "required": ["name"],
                            },
                        },
                        "reference_ref": {
                            "type": "string",
                            "description": (
                                "What a similarity criterion was measured "
                                "against -- the artifact the task gave, not a "
                                "SMILES you retyped. Required whenever "
                                "'criteria' includes a similarity or Tanimoto "
                                "bound, because that number means nothing "
                                "without the thing it compares to. For a "
                                "molecular similarity that is the reference "
                                "ligand; for an interaction similarity it is "
                                "the complex holding it."
                            ),
                            "x-aevom-reference": {"data_type": "sdf"},
                        },
                        "submit_despite_failures": {
                            "type": "boolean",
                            "description": (
                                "Submit even though a criterion fails. Use this "
                                "only once you have spent the search looking for "
                                "an alternative and are deliberately handing in "
                                "the closest molecule you measured; say so in "
                                "'notes'."
                            ),
                        },
                    },
                    "required": [],
                },
            },
        }

    async def _oracle_calls_left(self) -> int | None:
        """How many budgeted oracle calls this session still has.

        None means the deployment configures no budgets at all, which is not the
        same as zero: an unbudgeted session can always measure another molecule,
        so a failing answer there is never forced.
        """
        try:
            states = await budget.get_budget_states(self._session_id)
        except Exception:  # noqa: BLE001 - a missing counter must not block a submission
            logger.exception("Could not read tool budgets for the submission gate")
            return None
        if not states:
            return None
        return sum(max(state.remaining, 0) for state in states)

    # Criterion names that mean "how close is this to the molecule I started
    # from". A similarity floor is only meaningful relative to a specific
    # molecule, so the gate asks which one.
    _SIMILARITY_NAMES = ("tanimoto", "similarity")

    # ...except when the thing being compared is a binding mode rather than a
    # structure. An interaction similarity is still measured against a stored
    # artifact -- the complex holding the reference ligand -- so it is anchored
    # the same way, but the mistake it is prone to is a different one and the
    # refusal has to name the right one.
    _INTERACTION_NAMES = ("interaction_similarity", "interaction similarity")

    @classmethod
    def _is_interaction_similarity(cls, name: str) -> bool:
        lowered = name.lower()
        return any(token in lowered for token in cls._INTERACTION_NAMES)

    async def _unanchored_similarity(
        self,
        verdicts: list[criteria_rules.CriterionVerdict],
        reference_ref: Any,
    ) -> str | None:
        """Refuse a similarity claim that is not tied to a stored artifact.

        A similarity number says nothing without the thing it was measured
        against. For a molecular similarity the expensive failure is measuring
        against a retyped copy of the reference: one run re-wrote its reference
        with a substituent moved two ring positions, measured 0.7609 against a
        floor of 0.7, and was scored at 0.5957 -- the chemistry was fine and the
        comparison was against the wrong molecule.

        For an interaction similarity the structure is the same and the trap is
        not. There the number is a set Jaccard against a target binding mode,
        and it goes wrong by comparing against one pose instead of the
        consensus, or by counting a contact's kind as matching when the
        vocabularies differ. Either way the fix is to name the artifact and let
        ``plip_interactions`` do the comparison.

        Returns the refusal text, or None when there is nothing to object to.
        """
        claimed = [
            verdict.name
            for verdict in verdicts
            if any(token in verdict.name.lower() for token in self._SIMILARITY_NAMES)
        ]
        if not claimed:
            return None

        reference = reference_ref.strip() if isinstance(reference_ref, str) else ""
        if not reference:
            interaction = [n for n in claimed if self._is_interaction_similarity(n)]
            if interaction and len(interaction) == len(claimed):
                return (
                    f"Not submitted: {', '.join(interaction)} compares this "
                    f"answer's binding mode with a target one, and "
                    f"'reference_ref' does not say which. Pass the stored "
                    f"complex holding the reference ligand, and get the number "
                    f"from plip_interactions with that same reference in "
                    f"'reference_refs' -- comparing two tables by eye, or "
                    f"against a single pose rather than the consensus, is how "
                    f"this is misread."
                )
            return (
                f"Not submitted: {', '.join(claimed)} compares this answer with "
                f"another molecule, and 'reference_ref' does not say which. Pass "
                f"the stored reference the task gave for it (e.g. "
                f"'sdf_a1b2c3d4'), and measure the similarity against the "
                f"molecule loaded from that artifact rather than against a "
                f"SMILES you wrote out -- a retyped reference has already cost a "
                f"run its similarity gate while its own check read 0.76."
            )

        if self._storage is not None:
            try:
                exists = await self._storage.exists(reference)
            except InvalidReferenceError:
                exists = False
            if not exists:
                return (
                    f"Not submitted: 'reference_ref' is '{reference}', which is "
                    f"not an artifact in this session. Pass the reference the "
                    f"task gave for the molecule you measured similarity against."
                )

        return None

    @staticmethod
    def _refusal(
        failed: list[criteria_rules.CriterionVerdict],
        verdicts: list[criteria_rules.CriterionVerdict],
        calls_left: int | None,
    ) -> str:
        """Explain which requirements fail, and what to do instead.

        The agent that reaches this point has usually done the measurement
        correctly and is about to discard the result, so the message leads with
        the arithmetic rather than with advice.
        """
        count = "requirement" if len(failed) == 1 else "requirements"
        headline = (
            f"Not submitted: {len(failed)} of {len(verdicts)} stated {count} "
            f"fail on this answer."
        )
        lines = [headline, "", criteria_rules.render(verdicts), ""]

        if calls_left is None:
            lines.append(
                "This session has no oracle call budget, so nothing stops you "
                "measuring another molecule."
            )
        else:
            lines.append(
                f"You have {calls_left} budgeted oracle call(s) left."
            )

        lines.append(
            "Look first at candidates you have already scored -- the molecule "
            "that clears what this one misses is often already in your own "
            "results -- then widen the enumeration and screen again. A failing "
            "value here is a failing answer, not a near miss, however small the "
            "shortfall looks."
        )
        lines.append(
            "If the search is genuinely exhausted and this is the closest "
            "molecule you measured, call again with "
            "submit_despite_failures=true and say so in 'notes'."
        )
        return "\n".join(lines)

    async def _store_inline(
        self, content: str, declared_type: str | None, label: str | None
    ) -> tuple[str, str]:
        """Store an inline answer, returning its reference and type."""
        payload = content.encode("utf-8")
        data_type, _ = infer_data_type(declared_type, None, payload)
        # An inline answer with no recognizable format is prose, and prose is
        # exactly what the 'text' type is for -- unlike the upload endpoint,
        # there is no file here whose type we might be discarding.
        type_value = data_type.value if data_type is not None else "text"

        reference = await self._storage.store(
            data_type=type_value,
            content=payload,
            metadata={"source": "submit_artifact", "inline": True},
            description=label or "Submitted answer",
        )
        return reference, type_value

    _MOLECULAR_CRITERIA_HINTS = (
        "smiles",
        "mw",
        "molecular_weight",
        "logp",
        "tpsa",
        "hbd",
        "hba",
        "rotatable",
        "sa_score",
        "pains",
        "brenk",
        "tanimoto",
        "scaffold_mcs",
        "cyp3a4",
        "herg",
        "bbb",
        "ames",
        "clearance",
        "caco2",
        "solubility",
        "binding_affinity",
        "boltz_binding_probability",
        "fragment_incorporation",
    )

    _NON_SMILES_TYPES = frozenset(
        {"mmcif", "pdb", "sdf", "csv", "png", "array", "json", "zip", "mtz", "ccp4", "dx"}
    )

    _AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

    @classmethod
    def _expects_smiles(
        cls,
        label: str | None,
        declared_type: str | None,
        verdicts: list[criteria_rules.CriterionVerdict],
    ) -> bool:
        if (declared_type or "").strip().lower() in ("smiles", "smi"):
            return True
        if label and label.strip().lower().endswith((".smi", ".smiles")):
            return True
        for v in verdicts:
            low = v.name.lower()
            if any(tok in low for tok in cls._MOLECULAR_CRITERIA_HINTS):
                return True
        return False

    @classmethod
    def _validate_smiles_text(cls, text: str, source_label: str) -> str | None:
        stripped = text.strip()
        if not stripped:
            return f"Not submitted: {source_label} is empty, not a SMILES string."
        first_line = stripped.splitlines()[0].strip()
        if first_line.startswith("data_") or "_atom_site." in stripped[:500]:
            return (
                f"Not submitted: {source_label} contains mmCIF structure text, not a "
                "SMILES string. Pass the molecule's SMILES string directly in "
                "content=... with data_type='smiles'."
            )
        if first_line.startswith(("ATOM  ", "HETATM", "HEADER", "COMPND", "REMARK")):
            return (
                f"Not submitted: {source_label} contains PDB structure text, not a "
                "SMILES string. Pass the molecule's SMILES string directly in "
                "content=... with data_type='smiles'."
            )
        if "V2000" in stripped[:400] or "V3000" in stripped[:400] or "\nM  END" in stripped:
            return (
                f"Not submitted: {source_label} contains an SDF/MOL block, not a "
                "SMILES string. Pass the molecule's SMILES string directly in "
                "content=... with data_type='smiles'."
            )
        if first_line.lower().startswith("smiles,") or (
            "," in first_line and len(stripped.splitlines()) > 1
        ):
            return (
                f"Not submitted: {source_label} looks like a CSV table, not a "
                "single SMILES string. Pass the winning molecule's SMILES string "
                "directly in content=... with data_type='smiles'."
            )
        compact = "".join(stripped.split())
        if len(compact) >= 40 and all(ch in cls._AMINO_ACIDS for ch in compact):
            return (
                f"Not submitted: {source_label} looks like a protein amino-acid "
                f"sequence ({len(compact)} uppercase residues), not a small-molecule "
                "SMILES string. Pass the ligand SMILES in content=... with "
                "data_type='smiles'."
            )
        return None

    @staticmethod
    def _validate_python_syntax(text: str, label: str | None) -> str | None:
        try:
            compile(text, label or "<submission.py>", "exec")
        except SyntaxError as exc:
            return (
                f"Not submitted: Python syntax error in {label or 'submission'} "
                f"at line {exc.lineno}: {exc.msg}. Fix the syntax error (for SMILES "
                "or SMARTS containing backslashes like '\\N' or '\\c', use raw "
                "strings r'...') and submit again."
            )
        return None

    @staticmethod
    def _extract_claimed_smiles(text: str) -> list[str]:
        """Extract SMILES explicitly claimed as the answer in label/notes.

        Conservative on purpose so mentions of input fragments or parent
        scaffolds ('grown from Cc1ccccc1F') never trigger false positives.
        """
        import re

        if not text:
            return []
        claimed: list[str] = []
        # Match tokens that clearly look like molecular SMILES (ring digits or
        # structural punctuation like =, #, (), [], and only valid SMILES chars).
        smiles_tok = r"[A-Za-z0-9@+\-\[\]\(\)\\/=#$%.*]{6,}"
        patterns = [
            re.compile(rf"(?:SMILES|smiles)\s*[:=]\s*`?({smiles_tok})`?"),
            re.compile(
                rf"(?:candidate|molecule|answer|solution|submitting)\s*(?:is\s*)?(?::|\()\s*`?({smiles_tok})`?",
                re.IGNORECASE,
            ),
        ]
        skip_ctx = re.compile(
            r"(?:fragment|scaffold|parent|original|reference|input|from|starting|baseline)\s*[:(\s`]*$",
            re.IGNORECASE,
        )
        for pat in patterns:
            for m in pat.finditer(text):
                tok = m.group(1).rstrip(".,;:)]`")
                # Balance trailing ')' if the regex captured an enclosing paren
                while tok.endswith(")") and tok.count(")") > tok.count("("):
                    tok = tok[:-1]
                # Require at least one structural SMILES cue (ring digit or bond/bracket)
                if not re.search(r"[0-9=#\(\)\[\]]", tok):
                    continue
                # Must contain at least one organic atom letter
                if not re.search(r"[CNOSPFIBrcnosp]", tok):
                    continue
                # Skip plain words/numbers/artifact refs like smiles_12345678
                if "_" in tok or tok.lower().startswith(("smiles_", "sdf_", "pdb_", "mmcif_", "csv_", "json_")):
                    continue
                prefix = text[max(0, m.start() - 32) : m.start()]
                if skip_ctx.search(prefix):
                    continue
                if tok not in claimed:
                    claimed.append(tok)
        return claimed

    @classmethod
    def _check_smiles_ref_consistency(
        cls,
        *,
        artifact_ref: str,
        stored_text: str,
        label: str | None,
        notes: str | None,
    ) -> str | None:
        """Refuse when artifact_ref points to a different SMILES than label/notes claims."""
        stored_lines = [ln.strip() for ln in stored_text.splitlines() if ln.strip()]
        if not stored_lines:
            return None
        stored_smiles = stored_lines[0].split()[0]
        combined = "\n".join(p for p in (label, notes) if p)
        if not combined or stored_smiles in combined:
            return None
        claimed = cls._extract_claimed_smiles(combined)
        if not claimed:
            return None
        from api.conversations.candidates import canonical

        stored_canon = canonical(stored_smiles)
        for cand in claimed:
            cand_canon = canonical(cand)
            if cand_canon == stored_canon or cand == stored_smiles:
                return None
        return (
            f"Not submitted: artifact_ref '{artifact_ref}' actually stores SMILES "
            f"'{stored_smiles}', which does not match '{claimed[0]}' named in your "
            f"label/notes. Pass content='{claimed[0]}' with data_type='smiles' "
            "directly instead of reusing a stale 'smiles_*' reference."
        )

    async def _validate_deliverable(
        self,
        *,
        artifact_ref: str,
        content: str | None,
        declared_type: str | None,
        data_type: str,
        label: str | None,
        notes: str | None = None,
        verdicts: list[criteria_rules.CriterionVerdict],
    ) -> tuple[str | None, str | None]:
        expects_smiles = self._expects_smiles(label, declared_type, verdicts)
        if artifact_ref and expects_smiles and data_type in self._NON_SMILES_TYPES:
            return (
                f"Not submitted: '{artifact_ref}' has type '{data_type}', not a "
                "SMILES string. Pass the molecule's SMILES string directly in "
                "content=... with data_type='smiles' (or a 'smiles_...' reference), "
                f"not a {data_type} complex, pose, or table reference."
            ), None

        raw_text: str | None = content
        if raw_text is None and artifact_ref and (
            expects_smiles
            or data_type in ("smiles", "python")
            or (label and label.strip().lower().endswith(".py"))
        ):
            try:
                raw_bytes = await self._storage.retrieve(artifact_ref)
                raw_text = raw_bytes.decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                raw_text = None

        resolved_smiles: str | None = None
        if raw_text is not None:
            if expects_smiles or data_type == "smiles":
                source_label = f"'{artifact_ref}'" if artifact_ref else "inline content"
                smiles_err = self._validate_smiles_text(raw_text, source_label)
                if smiles_err:
                    return smiles_err, None
                lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                if lines:
                    resolved_smiles = lines[0].split()[0]
                if artifact_ref:
                    mismatch = self._check_smiles_ref_consistency(
                        artifact_ref=artifact_ref,
                        stored_text=raw_text,
                        label=label,
                        notes=notes,
                    )
                    if mismatch:
                        return mismatch, None

            is_python = (
                (declared_type or "").strip().lower() in ("python", "py")
                or data_type == "python"
                or (label is not None and label.strip().lower().endswith(".py"))
            )
            if is_python:
                py_err = self._validate_python_syntax(raw_text, label)
                if py_err:
                    return py_err, None

        return None, resolved_smiles

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Record a submission for the current session."""
        artifact_ref = (arguments.get("artifact_ref") or "").strip()
        content = arguments.get("content")
        declared_type = arguments.get("data_type")
        label = (arguments.get("label") or "").strip() or None
        notes = (arguments.get("notes") or "").strip() or None

        if self._storage is None:
            return ToolResult.error(
                "Storage service not available, so a submission cannot be "
                "recorded. Report your answer in your reply instead."
            )

        if not artifact_ref and not content:
            return ToolResult.error(
                "Nothing to submit. Pass 'artifact_ref' for a stored artifact, "
                "or 'content' for a short answer written inline."
            )

        # Checked before anything is stored, so a refusal leaves no half-made
        # submission behind.
        supplied = arguments.get("criteria")
        override = bool(arguments.get("submit_despite_failures"))
        verdicts: list[criteria_rules.CriterionVerdict] = []
        forced: list[criteria_rules.CriterionVerdict] = []

        if supplied is not None:
            verdicts, problems = criteria_rules.evaluate_criteria(supplied)
            if problems:
                return ToolResult.error(
                    "Not submitted: the criteria could not be evaluated, so "
                    "nothing was checked.\n  "
                    + "\n  ".join(problems)
                    + "\nFix the criteria and call again. A requirement that "
                    "was not checked is not a requirement that was met."
                )

            similarity_problem = await self._unanchored_similarity(
                verdicts, arguments.get("reference_ref")
            )
            if similarity_problem is not None:
                return ToolResult.error(similarity_problem)

            failed = criteria_rules.failures(verdicts)
            if failed:
                calls_left = await self._oracle_calls_left()
                # An exhausted budget cannot be sent back to re-measure, so the
                # gate reports and lets it through; anything else would end the
                # task with no answer at all.
                if not override and (calls_left is None or calls_left > 0):
                    return ToolResult.error(
                        self._refusal(failed, verdicts, calls_left)
                    )
                forced = failed

        resolved_smiles: str | None = None
        if artifact_ref:
            try:
                exists = await self._storage.exists(artifact_ref)
            except InvalidReferenceError:
                exists = False
            if not exists:
                return ToolResult.error(
                    f"No artifact found for '{artifact_ref}', so it cannot be "
                    "submitted. Check the reference with "
                    "search_session_history, or pass the answer as 'content'."
                )
            data_type = self._storage.get_data_type(artifact_ref)
            format_problem, resolved_smiles = await self._validate_deliverable(
                artifact_ref=artifact_ref,
                content=None,
                declared_type=declared_type,
                data_type=data_type,
                label=label,
                notes=notes,
                verdicts=verdicts,
            )
            if format_problem is not None:
                return ToolResult.error(format_problem)
        else:
            if len(content) > MAX_INLINE_CHARS:
                return ToolResult.error(
                    f"Inline content is {len(content)} characters, over the "
                    f"{MAX_INLINE_CHARS} limit. Store it with python_execute "
                    "(aevom.store) and submit the reference instead."
                )
            inferred_dt, _ = infer_data_type(declared_type, None, content.encode("utf-8"))
            preview_type = inferred_dt.value if inferred_dt is not None else "text"
            format_problem, resolved_smiles = await self._validate_deliverable(
                artifact_ref="",
                content=content,
                declared_type=declared_type,
                data_type=preview_type,
                label=label,
                notes=notes,
                verdicts=verdicts,
            )
            if format_problem is not None:
                return ToolResult.error(format_problem)
            artifact_ref, data_type = await self._store_inline(
                content, declared_type, label
            )

        record = build_submission_record(
            artifact_ref,
            data_type,
            label,
            notes,
            criteria=[
                {
                    "name": verdict.name,
                    "passed": verdict.passed,
                    "detail": verdict.detail,
                    "margin": verdict.margin,
                    "kind": verdict.kind,
                }
                for verdict in verdicts
            ]
            or None,
        )
        record_ref = await self._storage.store(
            data_type="json",
            content=json.dumps(record, indent=2).encode("utf-8"),
            metadata=build_submission_metadata(
                artifact_ref,
                data_type,
                label=label,
                notes=notes,
                session_id=self._session_id,
            ),
            description=f"Submitted answer: {label or artifact_ref}",
        )

        logger.info(
            "Session %s submitted %s (%s) as %s",
            self._session_id,
            artifact_ref,
            data_type,
            record_ref,
        )

        message = (
            f"Submitted '{artifact_ref}' ({data_type}) as the answer"
            + (f": {label}." if label else ".")
        )
        if resolved_smiles and data_type == "smiles":
            message += f"\nSubmitted SMILES: {resolved_smiles}"
        if notes:
            message += f" Recorded rationale: {notes}"

        if verdicts:
            message += "\n\nChecked against the criteria you supplied:\n"
            message += criteria_rules.render(verdicts)
            if forced:
                names = ", ".join(verdict.name for verdict in forced)
                message += (
                    f"\n\nSubmitted with {len(forced)} failing requirement(s) "
                    f"({names}) because the search is over. That is recorded in "
                    f"the submission."
                )
                # An override taken with budget still in hand is worth naming:
                # across twenty-three failed runs the median submission left
                # eleven of fifteen property-oracle calls unspent, each of which
                # could have carried 256 molecules.
                unspent = await self._oracle_calls_left()
                if unspent:
                    message += (
                        f" Note that {unspent} oracle call(s) were still "
                        f"available when you did."
                    )
            else:
                tightest = criteria_rules.narrowest(verdicts)
                if tightest is not None:
                    message += (
                        f"\n\nEverything you listed passes. The least room to "
                        f"spare is {tightest.name}, at {tightest.margin:+.3g} of "
                        f"its threshold -- that is the one a disagreement "
                        f"between two models takes away first."
                    )
        elif data_type in ("smiles", "text"):
            # Silence here used to read as approval. It is not: nothing was
            # checked, because nothing was passed.
            message += (
                "\n\nNo criteria were supplied, so no requirement was checked. "
                "If the task stated numeric bounds, pass them in 'criteria' with "
                "the values you measured on this molecule."
            )

        return ToolResult.text(
            message,
            metadata={
                "submitted_ref": artifact_ref,
                "submitted_data_type": data_type,
                "submission_record_ref": record_ref,
                "label": label,
                "criteria_checked": len(verdicts),
                "criteria_failed": [verdict.name for verdict in forced],
            },
        )
