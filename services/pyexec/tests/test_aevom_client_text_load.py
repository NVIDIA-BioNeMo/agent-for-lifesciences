# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading text artifacts and recovering from an incorrect JSON loader."""

import pytest

from app.aevom_client import AevomClient, AevomError


class StubClient(AevomClient):
    def __init__(self, payload):
        super().__init__(session_token="tok", backend_url="http://backend:8000")
        self.payload = payload.encode()

    def _fetch_data(self, reference):
        return self.payload


@pytest.mark.parametrize("reference,content", [
    ("msa_example", ">query\nACDE\n>hit\nAC-E\n"),
    ("text_example", "Python output\n"),
])
def test_text_artifact_loading_and_json_error(reference, content):
    client = StubClient(content)
    assert client.load(reference) == content
    assert client.load_text(reference) == content
    with pytest.raises(AevomError) as caught:
        client.load_json(reference)
    assert f"aevom.load_text('{reference}')" in str(caught.value)


def test_json_loading_remains_strict_and_accepts_json_in_text_artifact():
    assert StubClient('{"ok": true}').load_json("text_example") == {"ok": True}
    with pytest.raises(AevomError) as caught:
        StubClient("not json").load_json("json_example")
    assert "Could not parse" in str(caught.value)
    assert "load_text" not in str(caught.value)
