# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for guarded subscript augmented assignment in the Python sandbox."""

from app.sandbox import execute_code


class TestAugmentedSubscriptAssignment:
    def test_dict_item_augmented_assignment_succeeds(self):
        result = execute_code("d = {'a': 2}\nd['a'] += 3\nresult = d")
        assert result["success"] is True, result["error"]
        assert result["result"] == {"a": 5}

    def test_list_item_augmented_assignment_succeeds(self):
        result = execute_code("l = [10, 20]\nl[0] -= 4\nl[1] *= 3\nresult = l")
        assert result["success"] is True, result["error"]
        assert result["result"] == [6, 60]

    def test_counter_and_defaultdict_augmented_assignment_succeed(self):
        result = execute_code(
            "from collections import Counter, defaultdict\n"
            "c = Counter()\n"
            "dd = defaultdict(int)\n"
            "for x in ['a', 'a', 'b']:\n"
            "    c[x] += 1\n"
            "    dd[x] += 2\n"
            "result = {'c': dict(c), 'dd': dict(dd)}"
        )
        assert result["success"] is True, result["error"]
        assert result["result"] == {
            "c": {"a": 2, "b": 1},
            "dd": {"a": 4, "b": 2},
        }

    def test_numpy_1d_and_2d_slice_augmented_assignment_succeed(self):
        result = execute_code(
            "import numpy as np\n"
            "arr = np.zeros((2, 3))\n"
            "arr[0] += 2.0\n"
            "arr[1, 1:] += 5.0\n"
            "result = arr.tolist()"
        )
        assert result["success"] is True, result["error"]
        assert result["result"] == [[2.0, 2.0, 2.0], [0.0, 5.0, 5.0]]

    def test_nested_container_augmented_assignment_succeeds(self):
        result = execute_code(
            "grid = [[1, 2], [3, 4]]\n"
            "grid[1][0] += 10\n"
            "result = grid"
        )
        assert result["success"] is True, result["error"]
        assert result["result"] == [[1, 2], [13, 4]]

    def test_attribute_augmented_assignment_remains_forbidden(self):
        result = execute_code(
            "class Box:\n"
            "    x = 1\n"
            "b = Box()\n"
            "b.x += 1"
        )
        assert result["success"] is False
        assert "attributes is not allowed" in (result["error"] or "")

    def test_non_container_object_subscript_augassign_is_blocked_by_write_guard(self):
        class CustomMapping:
            def __getitem__(self, k):
                return 1

            def __setitem__(self, k, v):
                pass

        result = execute_code("obj[0] += 1", context={"obj": CustomMapping()})
        assert result["success"] is False
        assert "Write operations are restricted" in (result["error"] or "")


class TestPandasIndexerWrites:
    def test_dataframe_loc_iloc_at_iat_assignment_succeeds(self):
        result = execute_code(
            "import pandas as pd\n"
            "df = pd.DataFrame({'x': [1, -2, 3], 'y': [0.0, 0.0, 0.0], 'flag': [False, False, False]})\n"
            "df.loc[df['x'] > 0, 'y'] = 99.0\n"
            "df.loc[df['x'] < 0, 'flag'] = True\n"
            "df.iloc[1, 1] = -5.0\n"
            "df.at[0, 'flag'] = True\n"
            "df.iat[2, 0] = 30\n"
            "result = df.to_dict(orient='list')"
        )
        assert result["success"] is True, result["error"]
        assert result["result"] == {
            "x": [1, -2, 30],
            "y": [99.0, -5.0, 99.0],
            "flag": [True, True, False],
        }

    def test_dataframe_loc_augmented_assignment_succeeds(self):
        result = execute_code(
            "import pandas as pd\n"
            "df = pd.DataFrame({'score': [1.0, 2.0, 3.0]})\n"
            "df.loc[df['score'] >= 2.0, 'score'] += 10.0\n"
            "result = df['score'].tolist()"
        )
        assert result["success"] is True, result["error"]
        assert result["result"] == [1.0, 12.0, 13.0]

    def test_pandas_module_itself_remains_read_only(self):
        result = execute_code("import pandas as pd\npd.hacked = 1")
        assert result["success"] is False
        assert "Write operations are restricted" in (result["error"] or "")

