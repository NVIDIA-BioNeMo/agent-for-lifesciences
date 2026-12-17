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

"""The model is shown each tool's parameters as the tool declares them.

LangChain's own schema comes from the Pydantic args model, which keeps only
top-level types. Shown that, the model never learnt that crystal_ligands
entries are objects ({"resname": "3PG"}), and retried strings like
"3PG:A:500" until it gave up.
"""

import copy
from unittest.mock import MagicMock

from api.graph.llm import ChatAevomLLM
from api.graph.tools import _make_tool_wrapper
from api.tools.md import JobStatusTool, MDEquilibrateTool
from langchain_core.tools import StructuredTool
from pydantic import BaseModel


def _bound(*tools) -> dict[str, dict]:
    bound = ChatAevomLLM(client=MagicMock()).bind_tools(list(tools))
    return {s["function"]["name"]: s["function"]["parameters"] for s in bound.kwargs["tools"]}


def _wrapped(tool):
    schema = tool.get_schema()
    return _make_tool_wrapper(schema["function"]["name"], schema)


def test_array_items_reach_the_model():
    props = _bound(_wrapped(MDEquilibrateTool()))["md_equilibrate"]["properties"]

    items = props["crystal_ligands"]["items"]
    assert items["type"] == "object"
    assert items["required"] == ["resname"]
    assert set(items["properties"]) == {"resname", "chain", "resnum", "template_ref"}
    assert props["ligand_refs"]["items"] == {"type": "string"}


def test_enums_and_limits_reach_the_model():
    md = _bound(_wrapped(MDEquilibrateTool()))["md_equilibrate"]["properties"]
    status = _bound(_wrapped(JobStatusTool()))["job_status"]

    assert md["charge_method"]["enum"] == ["nagl", "am1bcc"]
    assert status["properties"]["show"]["enum"] == ["live", "play"]
    assert (status["properties"]["wait_seconds"]["minimum"], status["properties"]["wait_seconds"]["maximum"]) == (0, 60)
    assert status["required"] == ["job_id"]


def test_backend_extensions_are_not_shown_and_the_declared_schema_is_untouched():
    tool = MDEquilibrateTool()
    declared = copy.deepcopy(tool.get_schema())

    params = _bound(_wrapped(tool))["md_equilibrate"]

    assert "x-aevom-reference" in declared["function"]["parameters"]["properties"]["ligand_refs"]
    assert "x-aevom-reference" not in params["properties"]["ligand_refs"]
    assert "x-aevom-reference" not in str(params)
    assert tool.get_schema() == declared


def test_a_tool_without_a_declared_schema_keeps_the_derived_one():
    class Args(BaseModel):
        query: str

    async def run(query: str) -> str:
        return query

    workflow = StructuredTool.from_function(coroutine=run, name="workflow", description="d", args_schema=Args)

    assert _bound(workflow)["workflow"]["properties"]["query"]["type"] == "string"
