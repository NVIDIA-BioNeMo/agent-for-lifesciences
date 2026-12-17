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

"""Tests that all expected builtins are accessible in the pyexec sandbox."""

"""Sandbox code can learn an unfamiliar API the usual way, and no further.

help(), docstrings and inspect.signature are how an agent finds out what the
aevom helpers take. The escape chain (__class__, __mro__, __subclasses__,
__globals__, __dict__, frames) stays closed, and each block says what to use.
"""

import pytest

from app.sandbox import HELP_MAX_CHARS, execute_code


def run(code: str) -> dict:
    return execute_code(code, timeout_seconds=20)


class TestNowAllowed:
    def test_help_prints_signature_and_docstring(self):
        result = run("import json\nhelp(json.dumps)")
        assert result["success"] is True
        assert "dumps(obj" in result["output"] and "Serialize" in result["output"]

    def test_help_of_a_big_module_is_truncated(self):
        result = run("help(np)")
        assert result["success"] is True
        assert "truncated" in result["output"]
        assert len(result["output"]) < HELP_MAX_CHARS + 200

    def test_help_without_an_argument_explains_the_sandbox(self):
        result = run("help()")
        assert result["success"] is True
        assert "dir(x)" in result["output"] and "help(aevom)" in result["output"]

    def test_help_of_a_name_string_does_not_import_it(self):
        result = run("help('os')")
        assert result["success"] is True
        assert "takes an object" in result["output"]
        assert "os.system" not in result["output"]

    @pytest.mark.parametrize("expression, expected", [
        ("json.dumps.__name__", "dumps"),
        ("json.dumps.__qualname__", "dumps"),
        ("json.dumps.__module__", "json"),
        ("type(3).__name__", "int"),
        ("json.dumps.__doc__.split()[0]", "Serialize"),
    ])
    def test_documentation_dunders_can_be_read(self, expression, expected):
        result = run(f"import json\nresult = {expression}")
        assert result["success"] is True, result["error"]
        assert result["result"] == expected

    def test_annotations_can_be_read(self):
        result = run("def f(a: int) -> float:\n    return a\nresult = sorted(f.__annotations__)")
        assert result["success"] is True, result["error"]
        assert result["result"] == ["a", "return"]

    def test_inspect_signature_and_getdoc(self):
        result = run(
            "import inspect\nimport json\n"
            "result = [str(inspect.signature(json.dumps)).startswith('(obj'), "
            "inspect.getdoc(json.dumps).startswith('Serialize'), inspect.isfunction(json.dumps)]"
        )
        assert result["success"] is True, result["error"]
        assert result["result"] == [True, True, True]

    def test_from_inspect_import_signature(self):
        result = run("from inspect import signature\nresult = str(signature(len))")
        assert result["success"] is True, result["error"]
        assert result["result"] == "(obj, /)"

    def test_getattr_takes_a_default(self):
        result = run(
            "import json\n"
            "result = [getattr(json, 'dumps', None) is json.dumps, getattr(json, 'no_such_name', 'fallback')]"
        )
        assert result["success"] is True, result["error"]
        assert result["result"] == [True, "fallback"]

    def test_print_and_help_keep_their_order(self):
        result = run("print('first')\nhelp(len)\nprint('last')")
        output = result["output"]
        assert output.index("first") < output.index("Return the number of items") < output.index("last")

    def test_print_inside_a_function_is_kept(self):
        result = run("def f():\n    print('inside')\nf()\nprint('after')")
        assert result["output"] == "inside\nafter\n"

    def test_printed_still_holds_module_level_prints(self):
        result = run("print('x')\nresult = printed")
        assert result["result"] == "x\n"


class TestStillBlocked:
    @pytest.mark.parametrize("expression, hint", [
        ("(3).__class__", "type(x)"),
        ("type(3).__mro__", "help(type(x))"),
        ("int.__subclasses__()", "help(x)"),
        ("len.__globals__", "help(fn)"),
        ("json.__dict__", "dir(x)"),
    ])
    def test_escape_dunders_are_rejected_with_an_alternative(self, expression, hint):
        result = run(f"import json\nresult = {expression}")
        assert result["success"] is False
        assert hint in result["error"]

    def test_the_classic_subclasses_chain_is_rejected(self):
        result = run("result = ().__class__.__bases__[0].__subclasses__()")
        assert result["success"] is False

    @pytest.mark.parametrize("call", ["getattr(f, '__globals__')", "getattr(f, '__globals__', None)"])
    def test_getattr_cannot_reach_the_escape_chain(self, call):
        result = run(f"def f():\n    pass\nresult = {call}")
        assert result["success"] is False
        assert "not allowed" in result["error"]

    def test_private_names_and_attributes_stay_private(self):
        assert run("_x = 1")["success"] is False
        result = run("result = aevom._session_token")
        assert result["success"] is False
        assert "private" in result["error"]

    def test_documentation_dunders_cannot_be_assigned(self):
        result = run("def f():\n    pass\nf.__doc__ = 'changed'")
        assert result["success"] is False
        assert "read but not assigned" in result["error"]

    @pytest.mark.parametrize("name", ["currentframe", "stack", "getmembers", "getsource"])
    def test_inspect_is_a_subset_without_frames_or_members(self, name):
        result = run(f"import inspect\nresult = inspect.{name}")
        assert result["success"] is False
        assert "not available in the sandbox" in result["error"]
        assert "signature" in result["error"]

    def test_the_real_inspect_is_untouched_for_libraries(self):
        import inspect

        run("import inspect")
        assert hasattr(inspect, "currentframe")

    def test_pydoc_cannot_be_imported(self):
        assert run("import pydoc")["success"] is False

    @pytest.mark.parametrize("call", ["vars(json)", "globals()", "locals()"])
    def test_vars_globals_locals_point_to_dir_and_help(self, call):
        result = run(f"import json\nresult = {call}")
        assert result["success"] is False
        assert "Potentially dangerous call detected" in result["error"]
        assert "dir(obj)" in result["error"] and "help(obj)" in result["error"]
