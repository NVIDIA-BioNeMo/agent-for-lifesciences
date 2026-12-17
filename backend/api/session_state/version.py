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

"""The state file's format version, and what a reader does with someone else's.

The format is versioned on its own, independently of the aevom release:
``VERSION_NUMBER`` is a ``git describe`` string that is not reliably semver,
most releases do not touch the file, and a release must not be forced by a
format change (or the other way round). ``app_version`` is recorded only so an
error can say which aevom wrote the file.

The policy:

* MINOR is bumped for additive changes -- a new optional field or section.
  Readers ignore what they do not know and default what is missing, so any
  build reads any minor of its own major. A newer minor loads with a warning.
* MAJOR is bumped for breaking changes -- a rename, a removal, a change of
  meaning -- together with ``MIGRATIONS[old_major]``, a pure function that
  turns a document of that major into one of the next. Older majors down to
  ``MIN_SUPPORTED_MAJOR`` are upgraded by chaining them; a newer major is
  refused, since this build cannot know what changed.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable

STATE_FORMAT = "aevom-state"
# 1.1: conversations carry their compactions.
# 1.2: conversations carry their LCM summary DAG nodes.
STATE_VERSION: tuple[int, int] = (1, 2)
MIN_SUPPORTED_MAJOR = 1

# MIGRATIONS[n] turns a major-n document ({"manifest", "session", "artifacts",
# "viewer"}) into a major-(n+1) one. Empty until the format first breaks.
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}

_VERSION_PATTERN = re.compile(r"^(\d{1,4})\.(\d{1,4})$")


class StateVersionError(ValueError):
    """The file's format version is malformed or one this build cannot read."""


def app_version() -> str:
    """The running aevom's version, as the build stamped it."""
    return os.environ.get("VERSION_NUMBER", "0.0.0-dev")


def format_version(version: tuple[int, int] = STATE_VERSION) -> str:
    return f"{version[0]}.{version[1]}"


def parse_version(raw: Any) -> tuple[int, int]:
    """``"1.0"`` -> ``(1, 0)``."""
    match = _VERSION_PATTERN.match(raw) if isinstance(raw, str) else None
    if match is None:
        raise StateVersionError(
            f"The state file's version {raw!r} is not of the form MAJOR.MINOR, "
            "so it was not written by aevom."
        )
    return int(match.group(1)), int(match.group(2))


def check_version(
    manifest: dict[str, Any], current: tuple[int, int] = STATE_VERSION
) -> tuple[tuple[int, int], list[str]]:
    """Whether this build can read a file with ``manifest``.

    Returns:
        The file's version and any warnings to show the user.

    Raises:
        StateVersionError: If the version is malformed, newer in its major, or
            older than the oldest major this build can still upgrade.
    """
    version = parse_version(manifest.get("state_version"))
    saved_by = manifest.get("app_version") or "an unknown version"
    if version[0] > current[0]:
        raise StateVersionError(
            f"This state was saved by a newer aevom ({saved_by}, state format "
            f"{format_version(version)}). This server reads state format up to "
            f"{current[0]}.x; upgrade aevom to load it."
        )
    if version[0] < MIN_SUPPORTED_MAJOR:
        raise StateVersionError(
            f"This state was saved by an older aevom ({saved_by}, state format "
            f"{format_version(version)}), which this server no longer reads. "
            f"The oldest state format it loads is {MIN_SUPPORTED_MAJOR}.0."
        )
    warnings = []
    if version[0] == current[0] and version[1] > current[1]:
        warnings.append(
            f"Saved by a newer aevom ({saved_by}, state format "
            f"{format_version(version)}); some details may not be restored."
        )
    return version, warnings


def migrate(
    document: dict[str, Any],
    from_version: tuple[int, int],
    current: tuple[int, int] = STATE_VERSION,
    migrations: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Upgrade ``document`` from ``from_version``'s major to ``current``'s."""
    steps = MIGRATIONS if migrations is None else migrations
    major = from_version[0]
    while major < current[0]:
        step = steps.get(major)
        if step is None:
            raise StateVersionError(
                f"No upgrade from state format {major}.x to {major + 1}.x is available."
            )
        document = step(document)
        major += 1
    return document
