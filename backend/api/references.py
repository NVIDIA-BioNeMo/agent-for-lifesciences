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

"""The shape of an artifact reference, for code that finds them in text.

Kept outside ``api.storage`` and free of imports: the findings ledger and the
context assembler are also imported by the training agent, from a venv with no
database driver, and importing anything under ``api.storage`` would bring
SQLAlchemy with it.

A reference is ``{type}_{8 hex}``, where the type may itself contain an
underscore ("skill_file"), so the leading segments are matched greedily and
backtracked. ``:N`` optionally follows, naming one record of a multi-record
SDF; it is part of the reference, so a record is never mistaken for its file.
"""

import re

RECORD_SEPARATOR = ":"

REFERENCE_PATTERN = re.compile(r"\b([a-z]+(?:_[a-z]+)*_[a-f0-9]{8}(?::\d+)?)\b")
