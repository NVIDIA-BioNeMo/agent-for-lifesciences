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

"""Every tool that takes an MSA takes it the same way.

A folding tool is found by what it accepts -- a parameter carrying an ``msa``
``x-aevom-reference`` -- not by name, so a new one is held to the contract the
day it is registered: the shared ``msa_ref`` and ``msa`` fields from
``api.msa``, and a place in ``msa_search``'s list of consumers.
"""

import pytest

from api.msa import (
    chain_msa_ref_property,
    msa_mode_property,
    top_level_msa_ref_property,
)
from api.tools.msa_search import MSA_CONSUMERS
from api.tools.registry import ToolFilter, ToolRegistry, _register_default_tools


def _msa_reference_paths(node, path=()):
    """Paths to every schema node that takes an msa reference."""
    if isinstance(node, dict):
        if (node.get("x-aevom-reference") or {}).get("data_type") == "msa":
            yield path
        for key, value in node.items():
            yield from _msa_reference_paths(value, (*path, key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _msa_reference_paths(value, (*path, index))


def _registered_schemas() -> dict[str, dict]:
    registry = ToolRegistry(tool_filter=ToolFilter(allowlist=frozenset(), denylist=frozenset()))
    _register_default_tools(registry)
    return {name: registry.get(name).get_schema() for name in registry.tool_names}


def _consumers(schemas: dict[str, dict]) -> dict[str, list[tuple]]:
    found = {}
    for name, schema in schemas.items():
        paths = list(_msa_reference_paths(schema["function"]["parameters"]))
        if paths:
            found[name] = paths
    return found


@pytest.fixture
def schemas():
    # Built per test: the msa field's description names the deployment default,
    # which conftest sets for each test.
    return _registered_schemas()


def test_msa_search_lists_exactly_the_tools_that_take_an_msa(schemas):
    assert set(_consumers(schemas)) == set(MSA_CONSUMERS)


@pytest.mark.parametrize("tool_name", MSA_CONSUMERS)
def test_the_top_level_fields_are_the_shared_ones(schemas, tool_name):
    properties = schemas[tool_name]["function"]["parameters"]["properties"]

    assert properties["msa_ref"] == top_level_msa_ref_property()
    assert properties["msa"] == msa_mode_property()


@pytest.mark.parametrize("tool_name", MSA_CONSUMERS)
def test_every_chain_takes_its_own_msa_ref(schemas, tool_name):
    parameters = schemas[tool_name]["function"]["parameters"]
    paths = _consumers(schemas)[tool_name]
    chain_paths = [path for path in paths if path != ("properties", "msa_ref")]

    # Each tool has a list of chains, and every reference below the top level is
    # a chain's own, under the shared definition.
    assert chain_paths, f"{tool_name} has no per-chain msa_ref"
    for path in chain_paths:
        node = parameters
        for key in path:
            node = node[key]
        assert path[-1] == "msa_ref", path
        assert node == chain_msa_ref_property(), path
