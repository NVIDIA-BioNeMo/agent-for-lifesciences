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

import pytest

from app.sandbox import execute_code


class TestTier1Builtins:
    """Safe, commonly used in scientific code."""

    def test_next(self):
        result = execute_code("result = next(iter([10, 20, 30]))")
        assert result["success"] is True
        assert result["result"] == 10

    def test_iter(self):
        result = execute_code(
            "it = iter([1, 2, 3])\n"
            "result = [next(it), next(it)]"
        )
        assert result["success"] is True
        assert result["result"] == [1, 2]

    def test_frozenset(self):
        result = execute_code("result = len(frozenset([1, 2, 2, 3]))")
        assert result["success"] is True
        assert result["result"] == 3

    def test_bin(self):
        result = execute_code("result = bin(42)")
        assert result["success"] is True
        assert result["result"] == "0b101010"

    def test_ascii(self):
        result = execute_code("result = ascii('hello')")
        assert result["success"] is True
        assert result["result"] == "'hello'"


class TestTier2Builtins:
    """Safe, useful for OOP patterns in analysis code."""

    def test_object(self):
        result = execute_code(
            "class Foo(object):\n"
            "    pass\n"
            "result = isinstance(Foo(), object)"
        )
        assert result["success"] is True
        assert result["result"] is True

    def test_super(self):
        result = execute_code(
            "class Base(object):\n"
            "    def value(self):\n"
            "        return 42\n"
            "class Child(Base):\n"
            "    def value(self):\n"
            "        return super().value() + 1\n"
            "result = Child().value()"
        )
        assert result["success"] is True
        assert result["result"] == 43

    def test_classmethod(self):
        result = execute_code(
            "class C(object):\n"
            "    @classmethod\n"
            "    def make(cls):\n"
            "        return 99\n"
            "result = C.make()"
        )
        assert result["success"] is True
        assert result["result"] == 99

    def test_staticmethod(self):
        result = execute_code(
            "class C(object):\n"
            "    @staticmethod\n"
            "    def add(a, b):\n"
            "        return a + b\n"
            "result = C.add(3, 4)"
        )
        assert result["success"] is True
        assert result["result"] == 7

    def test_property(self):
        result = execute_code(
            "class C(object):\n"
            "    @property\n"
            "    def val(self):\n"
            "        return 7\n"
            "result = C().val"
        )
        assert result["success"] is True
        assert result["result"] == 7

    def test_bytearray(self):
        result = execute_code("result = list(bytearray(b'abc'))")
        assert result["success"] is True
        assert result["result"] == [97, 98, 99]

    def test_memoryview(self):
        result = execute_code("result = len(memoryview(b'hello'))")
        assert result["success"] is True
        assert result["result"] == 5


class TestTier3Skipped:
    """Async builtins should NOT be available in the sync sandbox."""

    def test_aiter_not_available(self):
        result = execute_code("result = aiter")
        assert result["success"] is False

    def test_anext_not_available(self):
        result = execute_code("result = anext")
        assert result["success"] is False


class TestArrayAndFrameWrites:
    """Item assignment into arrays and frames is analysis, not an escape."""

    @pytest.mark.parametrize("code, expected", [
        ("import numpy as np\na = np.zeros(3)\na[0] = 1\nresult = a.tolist()", [1.0, 0.0, 0.0]),
        ("import numpy as np\na = np.zeros(3)\na[a < 1] = 2\nresult = a.tolist()", [2.0, 2.0, 2.0]),
        ("import numpy as np\na = np.zeros((2, 2))\na[:, 0] = 5\nresult = a.tolist()", [[5.0, 0.0], [5.0, 0.0]]),
    ])
    def test_numpy_item_assignment(self, code, expected):
        result = execute_code(code)
        assert result["success"] is True, result["error"]
        assert result["result"] == expected

    def test_pandas_column_assignment(self):
        result = execute_code("import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})\ndf['b'] = df['a'] * 2\nresult = df['b'].tolist()")
        assert result["success"] is True, result["error"]
        assert result["result"] == [2, 4]

    def test_other_objects_stay_read_only(self):
        result = execute_code("import json\njson.dumps = None")
        assert result["success"] is False
        assert "Write operations are restricted" in result["error"]
        assert "module" in result["error"]

    def test_error_names_rejected_object_type(self):
        class ReadOnlyBox:
            x = 1

        result = execute_code("box.x = 2", context={"box": ReadOnlyBox()})
        assert result["success"] is False
        assert "Write operations are restricted" in result["error"]
        assert "ReadOnlyBox" in result["error"]

    def test_builtins_import_remains_blocked_for_user_code(self):
        from RestrictedPython import compile_restricted
        from app.sandbox import (
            ScientificComputingTransformer,
            _SAFE_BUILTINS_MODULE,
            _guarded_import,
        )

        res = execute_code("import builtins")
        assert res["success"] is False

        # RestrictedPython reserves `builtins` at compile time, and _guarded_import
        # rejects Python bytecode fromlist shapes (None or tuple).
        with pytest.raises(SyntaxError):
            compile_restricted(
                "import builtins", "<test>", "exec", policy=ScientificComputingTransformer
            )
        for fl in (None, ("open",)):
            with pytest.raises(ImportError):
                _guarded_import("builtins", {}, {}, fl, 0)

        # And the C-API fallback module itself never contains dangerous builtins.
        for forbidden in ("open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars"):
            assert not hasattr(_SAFE_BUILTINS_MODULE, forbidden)

