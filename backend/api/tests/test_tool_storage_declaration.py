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

"""A tool that touches storage must say so, or the registry never gives it any.

``ToolRegistry.execute`` injects the request's storage only into tools whose
``data_io_category`` is not TEXT_ONLY. A tool that reads ``self._storage``
while declaring TEXT_ONLY gets None in production and works in any test that
sets the storage context by hand. structure_query (every call failed) and
search_session_history (artifact search silently empty) both shipped that way.
"""

import inspect

from api.tools.base import BaseTool, DataIOCategory
from api.tools.registry import get_registry

_FRAMEWORK = {"BaseTool", "ContainerTool", "LocalTool", "BackgroundTool"}


def _own_source(tool: BaseTool) -> str:
    return "".join(
        inspect.getsource(cls)
        for cls in type(tool).__mro__
        if cls.__module__.startswith("api.") and cls.__name__ not in _FRAMEWORK
    )


def test_no_text_only_tool_reaches_for_storage():
    offenders = [
        name
        for name, tool in get_registry()._tools.items()
        if tool.data_io_category is DataIOCategory.TEXT_ONLY
        and ("self._storage" in _own_source(tool) or "storage=self" in _own_source(tool))
    ]
    assert not offenders, (
        f"{offenders} use self._storage but declare TEXT_ONLY, so the registry "
        "never injects storage into them"
    )
