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

"""The text transforms both sides of the degradation ladder share.

Production's assembler works on LangChain messages; training's rollout loop on
Responses API items. What each level does to a tool result must be identical
on both, so the transforms live here, in a module with no dependency beyond
the standard library: the training agent's venv has no LangChain, and when
these lived in the assembler the import failed there and training silently
ran without the ladder at all.
"""

from __future__ import annotations

from api.references import REFERENCE_PATTERN

# How much of a tool result survives at level 1. Enough to keep the shape of
# the answer -- a header, the first few fields -- without the payload.
PREVIEW_CHARS = 400

LEVEL_VERBATIM = 0
LEVEL_PREVIEW = 1
LEVEL_COLLAPSED = 2
LEVEL_SUMMARY = 3

# Tools whose result is a document rather than a measurement: calling one twice
# with the same arguments returns the same text, so only the newest copy needs
# to be in the prompt.
REPEATABLE_READS = frozenset({"load_skill", "load_skill_resource"})


def refs_in(text: str) -> list[str]:
    """Artifact references in ``text``, first occurrence first, no repeats."""
    seen: list[str] = []
    for ref in REFERENCE_PATTERN.findall(text or ""):
        if ref not in seen:
            seen.append(ref)
    return seen


def preview(text: str) -> str:
    """Head of a tool result plus a pointer to the whole thing.

    The reference matters more than the text. A model that can see
    ``pdb_c3c3c3c3`` can pass it to another tool or read it with
    ``python_execute``; a model shown four hundred characters of a PDB file
    can do neither.
    """
    text = text or ""
    refs = refs_in(text)
    if len(text) <= PREVIEW_CHARS:
        return text

    parts = [text[:PREVIEW_CHARS].rstrip(), "...[truncated to fit the context budget]"]
    if refs:
        parts.append(
            f"Full output is stored as {', '.join(refs)}; read it with python_execute."
        )
    return "\n".join(parts)


def one_line(text: str) -> str:
    """Collapse a tool result to a single line.

    Safe to be this aggressive because the [SESSION LOG] block in the envelope
    holds the scalars this call produced, verbatim and undegraded. What is
    dropped here is prose, not measurement.
    """
    text = (text or "").strip()
    first_line = text.split("\n", 1)[0].strip() if text else ""
    refs = refs_in(text)

    line = first_line[:160] if first_line else "(result elided)"
    if refs:
        line += f" [{', '.join(refs)}]"
    return line


def repeated_read_note(name: str, args: dict) -> str:
    """What an older copy of a repeated document read is replaced with."""
    label = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
    return (
        f"[{name}({label}) output omitted: the same content was loaded again "
        "later in this conversation; use that copy]"
    )
