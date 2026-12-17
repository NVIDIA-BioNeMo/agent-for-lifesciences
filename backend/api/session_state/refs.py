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

"""Renaming a saved session's identifiers to the ones its copy was given.

Artifact references are a global primary key and the session a file was saved
from may still exist, so an import cannot keep them: every artifact, job and
the session itself get new ids. The old ones are spread through everything
else -- metadata, message text, tool-call arguments, findings, job results,
the viewer's state -- so they are replaced wherever they occur as a whole token.
A record reference (``sdf_x:7``) keeps its record suffix.
"""

from __future__ import annotations

import re
from typing import Any

# Characters that may continue an identifier: a match must not be followed or
# preceded by one, so sdf_abcd1234 is not found inside sdf_abcd12345.
_WORD = "0-9A-Za-z_"


class RefMap:
    """Old identifier -> new identifier, applied to text and JSON trees."""

    def __init__(self, mapping: dict[str, str]):
        self.mapping = {old: new for old, new in mapping.items() if old and old != new}
        if self.mapping:
            alternatives = "|".join(
                re.escape(old) for old in sorted(self.mapping, key=len, reverse=True)
            )
            self._pattern: re.Pattern[str] | None = re.compile(
                rf"(?<![{_WORD}])({alternatives})(?![{_WORD}])"
            )
        else:
            self._pattern = None

    def get(self, old: str | None) -> str | None:
        """The new id for exactly ``old``, or None when it was not renamed."""
        return self.mapping.get(old) if old else None

    def text(self, value: str) -> str:
        if self._pattern is None or not value:
            return value
        return self._pattern.sub(lambda match: self.mapping[match.group(1)], value)

    def tree(self, value: Any) -> Any:
        """``value`` with every string in it rewritten, dict keys included."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {
                (self.text(key) if isinstance(key, str) else key): self.tree(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.tree(item) for item in value]
        return value
