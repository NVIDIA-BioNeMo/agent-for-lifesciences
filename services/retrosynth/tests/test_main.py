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

"""Endpoint tests with the planner stubbed.

The contract these pin down is the one the backend tool depends on: domain
failures come back as ``success: false`` with an explanation and HTTP 200,
readiness is a separate answer from liveness, and one molecule that blows up
does not lose the rest of the batch.
"""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.planner import ModelUnavailableError


class StubPlanner:
    """Stands in for AiZynthFinder, with no models anywhere near it."""

    config_path = "/models/config.yml"

    def __init__(self, *, is_ready: bool = True, error: str | None = None):
        self._ready = is_ready
        self._error = error
        self.planned: list[tuple[str, float | None]] = []
        self.raises: dict[str, Exception] = {}

    def ready(self) -> bool:
        return self._ready

    def config_present(self) -> bool:
        return self._ready

    def load_error(self):
        return self._error

    def describe(self) -> dict:
        return {"config_path": self.config_path, "loaded": self._ready}

    def plan(self, smiles: str, time_limit_s=None) -> dict:
        self.planned.append((smiles, time_limit_s))
        if smiles in self.raises:
            raise self.raises[smiles]
        return {"smiles": smiles, "solved": True, "steps": 2, "depth": 2}


@pytest.fixture
def client(monkeypatch):
    """A client whose planner is a stub, installed per test."""

    def use(planner: StubPlanner) -> TestClient:
        monkeypatch.setattr(main, "get_planner", lambda: planner)
        return TestClient(main.app)

    return use


class TestHealthAndReadiness:
    def test_health_is_healthy_with_models(self, client):
        response = client(StubPlanner()).get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
        assert response.json()["models_present"] is True

    def test_health_is_degraded_but_alive_without_models(self, client):
        # Alive, deliberately: a container with no optional models mounted
        # must not be restarted in a loop.
        response = client(StubPlanner(is_ready=False)).get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "degraded"

    def test_ready_is_503_without_models(self, client):
        response = client(StubPlanner(is_ready=False)).get("/ready")
        assert response.status_code == 503
        assert "docs/retrosynthesis.md" in response.json()["error"]

    def test_ready_is_200_with_models(self, client):
        response = client(StubPlanner()).get("/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"

    def test_ready_reports_a_load_failure_rather_than_the_generic_hint(self, client):
        planner = StubPlanner(is_ready=False, error="ONNX runtime exploded")
        response = client(planner).get("/ready")
        assert response.json()["error"] == "ONNX runtime exploded"


class TestPlanEndpoint:
    def test_plans_each_molecule(self, client):
        planner = StubPlanner()
        response = client(planner).post(
            "/plan", json={"smiles": ["CCO", "CCN"], "time_limit_s": 5}
        )
        body = response.json()
        assert body["success"] is True
        assert [row["smiles"] for row in body["results"]] == ["CCO", "CCN"]
        assert planner.planned == [("CCO", 5.0), ("CCN", 5.0)]

    def test_empty_request_is_a_domain_failure_not_a_422(self, client):
        response = client(StubPlanner()).post("/plan", json={"smiles": []})
        assert response.status_code == 200
        assert response.json()["success"] is False
        assert "No SMILES" in response.json()["error"]

    def test_blank_entries_are_dropped(self, client):
        planner = StubPlanner()
        response = client(planner).post("/plan", json={"smiles": ["  ", "CCO", ""]})
        assert response.json()["success"] is True
        assert [smiles for smiles, _ in planner.planned] == ["CCO"]

    def test_oversized_batch_is_refused_with_the_limit_named(self, client, monkeypatch):
        monkeypatch.setattr(main, "MAX_BATCH", 2)
        response = client(StubPlanner()).post(
            "/plan", json={"smiles": ["C", "CC", "CCC"]}
        )
        body = response.json()
        assert body["success"] is False
        assert "exceeds the 2 per request limit" in body["error"]

    def test_missing_models_refuse_the_batch_with_the_reason(self, client):
        planner = StubPlanner(is_ready=False, error="no config at /models/config.yml")
        body = client(planner).post("/plan", json={"smiles": ["CCO"]}).json()
        assert body["success"] is False
        assert "no config" in body["error"]

    def test_one_failing_molecule_does_not_lose_the_batch(self, client):
        planner = StubPlanner()
        planner.raises["BAD"] = ValueError("unparseable")
        body = client(planner).post("/plan", json={"smiles": ["CCO", "BAD", "CCN"]}).json()
        assert body["success"] is True
        assert [row["smiles"] for row in body["results"]] == ["CCO", "CCN"]
        assert body["failed"] == [{"smiles": "BAD", "error": "unparseable"}]

    def test_models_vanishing_mid_batch_stops_and_keeps_what_ran(self, client):
        # Nothing after this point can succeed, so repeating the same failure
        # per molecule would just be slower.
        planner = StubPlanner()
        planner.raises["GONE"] = ModelUnavailableError("models unmounted")
        body = client(planner).post(
            "/plan", json={"smiles": ["CCO", "GONE", "CCN"]}
        ).json()
        assert body["success"] is False
        assert body["error"] == "models unmounted"
        assert [row["smiles"] for row in body["results"]] == ["CCO"]
        assert ("CCN", None) not in planner.planned


class TestConfigEndpoint:
    def test_config_reports_what_is_loaded(self, client):
        body = client(StubPlanner()).get("/config").json()
        assert body["success"] is True
        assert body["config_path"] == "/models/config.yml"


class TestStartupWarmUp:
    """The lifespan hook, which is the only place EAGER_LOAD does anything.

    Worth pinning because the failure mode is asymmetric: an exception raised
    in a lifespan context manager aborts startup and takes the whole container
    with it, where the previous on_event hook would only have logged. A mounted
    config that turns out to be unreadable must still leave a service that can
    answer /health and say why it is degraded.
    """

    def _start(self, monkeypatch, planner, *, eager: bool) -> None:
        monkeypatch.setattr(main, "get_planner", lambda: planner)
        monkeypatch.setattr(main, "EAGER_LOAD", eager)
        with TestClient(main.app) as started:
            assert started.get("/health").status_code == 200

    def test_eager_load_warms_the_planner(self, monkeypatch):
        planner = StubPlanner()
        calls: list[int] = []
        monkeypatch.setattr(planner, "ready", lambda: calls.append(1) or True)
        self._start(monkeypatch, planner, eager=True)
        assert calls, "EAGER_LOAD should have loaded the models at boot"

    def test_boot_survives_a_failed_warm_up(self, monkeypatch):
        planner = StubPlanner(is_ready=False, error="config unreadable")

        def explode():
            raise RuntimeError("corrupt policy file")

        monkeypatch.setattr(planner, "ready", explode)
        # The assertion is that this does not raise: the container stays up.
        self._start(monkeypatch, planner, eager=True)

    def test_lazy_boot_does_not_touch_the_models(self, monkeypatch):
        planner = StubPlanner()
        calls: list[int] = []
        monkeypatch.setattr(planner, "ready", lambda: calls.append(1) or True)
        self._start(monkeypatch, planner, eager=False)
        assert not calls, "the default must not pay the load cost at boot"
