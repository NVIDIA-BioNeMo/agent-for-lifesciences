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

"""Tests for reading a stored CSV back inside the sandbox.

admet_predict tells the caller to "rank or filter the rest in python_execute".
The sandbox has neither `csv` nor `pandas` on its import allowlist, so until now
that meant splitting on commas by hand -- which breaks on the first quoted SMILES
containing one, and leaves a carriage return welded to the last field of every
row when the file was written with the csv module's default CRLF.

Measured over 120 benchmark runs: 64 tried `import pandas` or `import csv` and
were refused; 20 went on to raise a KeyError or TypeError on a column.
"""

import pytest

from app.aevom_client import AevomClient, AevomError, StorageError

CSV = (
    "smiles,CYP3A4_Veith,Clearance_Hepatocyte_AZ\n"
    "CCO,0.12,15.4\n"
    "c1ccccc1,0.88,3.2\n"
)


class _Stub(AevomClient):
    def __init__(self, payload):
        super().__init__(session_token="tok", backend_url="http://backend:8000")
        self._payload = payload

    def load(self, reference):  # noqa: D102 - test double
        return self._payload


class TestReadingItBack:
    def test_rows_are_keyed_by_the_file_s_own_headers(self):
        rows = _Stub(CSV).load_table("csv_x")

        assert [r["smiles"] for r in rows] == ["CCO", "c1ccccc1"]
        assert set(rows[0]) == {"smiles", "CYP3A4_Veith", "Clearance_Hepatocyte_AZ"}

    def test_numbers_come_back_as_numbers(self):
        rows = _Stub(CSV).load_table("csv_x")

        # The point: a threshold comparison must work without a cast.
        assert [r for r in rows if r["CYP3A4_Veith"] < 0.5] == [rows[0]]
        assert rows[1]["Clearance_Hepatocyte_AZ"] == pytest.approx(3.2)

    def test_a_smiles_with_a_comma_survives(self):
        # The hand-rolled split this replaces gets this wrong every time.
        payload = 'smiles,logp\n"CC(=O)N(C)C,x",1.5\n'
        rows = _Stub(payload).load_table("csv_x")

        assert rows[0]["smiles"] == "CC(=O)N(C)C,x"
        assert rows[0]["logp"] == pytest.approx(1.5)

    def test_crlf_does_not_stick_to_the_last_column(self):
        rows = _Stub("smiles,logp\r\nCCO,1.5\r\n").load_table("csv_x")

        assert rows[0]["logp"] == pytest.approx(1.5)

    def test_an_empty_table_is_empty_not_an_error(self):
        assert _Stub("smiles,logp\n").load_table("csv_x") == []

    def test_bytes_are_decoded(self):
        rows = _Stub(CSV.encode("utf-8")).load_table("csv_x")

        assert rows[0]["smiles"] == "CCO"

    def test_a_non_text_reference_says_so(self):
        with pytest.raises(AevomError) as caught:
            _Stub({"not": "csv"}).load_table("array_x")

        assert "not text" in str(caught.value)


class _StoreStub(AevomClient):
    def __init__(self):
        super().__init__(session_token="tok", backend_url="http://backend:8000")
        self.stored: list[tuple[str, str, dict | None, str | None]] = []
        self._artifacts: dict[str, str] = {}

    def store(self, data_type, content, metadata=None, description=None):
        ref = f"{data_type}_{len(self.stored) + 1:08d}"
        self.stored.append((data_type, content, metadata, description))
        self._artifacts[ref] = content
        return ref

    def load(self, reference):
        return self._artifacts[reference]


class TestStoreCsv:
    def test_stores_csv_string_and_round_trips_through_load_table(self):
        client = _StoreStub()
        ref = client.store_csv(CSV, description="DEL batch 2")

        assert ref.startswith("csv_")
        assert client.stored[0][0] == "csv"
        assert client.stored[0][3] == "DEL batch 2"
        rows = client.load_table(ref)
        assert [r["smiles"] for r in rows] == ["CCO", "c1ccccc1"]

    def test_stores_list_of_dicts_as_csv_and_round_trips(self):
        client = _StoreStub()
        rows_in = [
            {"SMILES": "CCO", "count_PGK2": 42},
            {"SMILES": "c1ccccc1", "count_PGK2": 17},
        ]
        ref = client.store_csv(rows_in, description="Batch 4")

        rows_out = client.load_table(ref)
        assert rows_out == rows_in

    def test_stores_list_of_sequences_with_fieldnames(self):
        client = _StoreStub()
        ref = client.store_csv(
            [["CCO", 10], ["CCC", 20]],
            fieldnames=["SMILES", "count"],
        )

        rows_out = client.load_table(ref)
        assert rows_out == [
            {"SMILES": "CCO", "count": 10},
            {"SMILES": "CCC", "count": 20},
        ]

    @pytest.mark.parametrize("bad", ["", "   ", [], 123, {"a": 1}])
    def test_rejects_empty_or_unsupported_inputs(self, bad):
        client = _StoreStub()
        with pytest.raises(StorageError):
            client.store_csv(bad)

    def test_stores_pandas_dataframe_and_round_trips_through_load_df(self):
        pd = pytest.importorskip("pandas")
        client = _StoreStub()
        df_in = pd.DataFrame(
            {"smiles": ["CCO", "c1ccccc1"], "score": [-8.1, -6.4]}
        )
        ref = client.store_csv(df_in, description="Docked hits")
        assert ref.startswith("csv_")

        df_out = client.load_df(ref)
        assert list(df_out.columns) == ["smiles", "score"]
        assert df_out["smiles"].tolist() == ["CCO", "c1ccccc1"]
        assert df_out["score"].tolist() == pytest.approx([-8.1, -6.4])

    def test_rejects_empty_dataframe(self):
        pd = pytest.importorskip("pandas")
        client = _StoreStub()
        with pytest.raises(StorageError):
            client.store_csv(pd.DataFrame())


class TestLoadDfAndPandasGuard:
    def test_load_df_auto_detects_tsv_and_json(self):
        pytest.importorskip("pandas")
        tsv = "smiles\tcount_PGK2\nCCO\t42\nc1ccccc1\t7\n"
        df_tsv = _Stub(tsv).load_df("csv_12345678")
        assert list(df_tsv.columns) == ["smiles", "count_PGK2"]
        assert df_tsv["count_PGK2"].tolist() == [42, 7]

        df_json = _Stub([{"smiles": "CCO", "q": 0.01}]).load_df("json_12345678")
        assert df_json["smiles"].tolist() == ["CCO"]
        assert df_json["q"].tolist() == pytest.approx([0.01])

    def test_pd_read_csv_wraps_multiline_csv_string_transparently(self):
        pytest.importorskip("pandas")
        from app.sandbox import execute_code

        code = (
            "import pandas as pd\n"
            "csv_text = 'smiles,score\\nCCO,-7.5\\nc1ccccc1,-6.2\\n'\n"
            "df = pd.read_csv(csv_text)\n"
            "result = [df['smiles'].tolist(), df['score'].tolist()]\n"
        )
        res = execute_code(code)
        assert res["success"] is True, res["error"]
        assert res["result"] == [["CCO", "c1ccccc1"], [-7.5, -6.2]]

    def test_pd_read_csv_on_stored_ref_resolves_or_gives_hint(self, monkeypatch):
        pytest.importorskip("pandas")
        import sys
        from app.sandbox import execute_code

        # Without an active aevom client, raises clear hint pointing to aevom.load_df().
        monkeypatch.delitem(sys.modules, "aevom", raising=False)
        res_no_client = execute_code(
            "import pandas as pd\ndf = pd.read_csv('csv_deadbeef')\n"
        )
        assert res_no_client["success"] is False
        assert "aevom.load_df('csv_deadbeef')" in res_no_client["error"]

        # With an active aevom client, resolves transparently!
        monkeypatch.setitem(sys.modules, "aevom", _Stub(CSV))
        res_with_client = execute_code(
            "import pandas as pd\n"
            "df = pd.read_csv('csv_deadbeef')\n"
            "result = df['smiles'].tolist()\n"
        )
        assert res_with_client["success"] is True, res_with_client["error"]
        assert res_with_client["result"] == ["CCO", "c1ccccc1"]

