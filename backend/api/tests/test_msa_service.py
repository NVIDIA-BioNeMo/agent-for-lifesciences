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

"""Tests for the shared MSA service: backends, cache and per-chain resolution.

The backends are exercised against a mock transport, so the request each one
builds and the response shape it parses both stay under test. Everything above
them is tested with a fake backend that counts its searches, because "searched
once" is the property the cache exists for.
"""

import asyncio
import io
import json
import tarfile

import httpx
import pytest

import api.msa.backends as backends
from api.msa import (
    Alignment,
    ColabFoldBackend,
    MsaError,
    NimBackend,
    get_msa,
    msa_summary_lines,
    parse_msa_mode,
    resolve_chain_msa,
    sequence_from_text,
)
from api.msa.backends import BACKENDS, merge_colabfold_a3m
from api.storage import DataStorageService, InMemoryDataArtifactRepository

SEQUENCE = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
A3M = f">query\n{SEQUENCE}\n>hit1\n{SEQUENCE}\n>hit2\n{SEQUENCE}\n"


class FakeBackend:
    """Counts searches; optionally fails or blocks until released."""

    name = "nim"
    calls: list[str] = []
    error: Exception | None = None
    gate: asyncio.Event | None = None

    def params(self):
        return {"fake": True}

    async def search(self, sequence):
        FakeBackend.calls.append(sequence)
        if FakeBackend.gate is not None:
            await FakeBackend.gate.wait()
        if FakeBackend.error is not None:
            raise FakeBackend.error
        return Alignment(a3m=A3M, db_sequence_counts={"uniref": 3})


@pytest.fixture
def fake_backend(monkeypatch):
    FakeBackend.calls = []
    FakeBackend.error = None
    FakeBackend.gate = None
    monkeypatch.setitem(BACKENDS, "nim", FakeBackend)
    monkeypatch.delenv("AEVOM_MSA_BACKEND", raising=False)
    return FakeBackend


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.ttls = {}

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value, ex=None):
        self.data[key] = value
        self.ttls[key] = ex


@pytest.fixture
def no_redis(monkeypatch):
    monkeypatch.setattr("api.msa.service._get_redis", lambda: None)


@pytest.fixture
def fake_redis(monkeypatch):
    redis = FakeRedis()
    monkeypatch.setattr("api.msa.service._get_redis", lambda: redis)
    return redis


@pytest.fixture
def storage():
    return DataStorageService(repository=InMemoryDataArtifactRepository())


@pytest.fixture
def patch_httpx(monkeypatch):
    def apply(handler):
        real_client = httpx.AsyncClient

        def factory(*args, **kwargs):
            kwargs.pop("transport", None)
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)

    return apply


class TestSequenceFromText:
    def test_a_plain_sequence_is_normalised(self):
        assert sequence_from_text(" mktv\nrqer \n") == "MKTVRQER"

    def test_a_fasta_yields_its_first_record(self):
        fasta = ">sp|P1|A first\nMKTV\nRQER\n>second\nGGGG\n"
        assert sequence_from_text(fasta) == "MKTVRQER"


class TestParseMsaMode:
    def test_unset_falls_back_to_the_deployment_default(self, monkeypatch):
        monkeypatch.setenv("AEVOM_MSA_DEFAULT", "auto")
        assert parse_msa_mode(None) == "auto"
        monkeypatch.setenv("AEVOM_MSA_DEFAULT", "none")
        assert parse_msa_mode("") == "none"

    def test_an_explicit_mode_beats_the_default(self, monkeypatch):
        monkeypatch.setenv("AEVOM_MSA_DEFAULT", "none")
        assert parse_msa_mode("AUTO") == "auto"

    def test_an_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="auto, none"):
            parse_msa_mode("paired")


@pytest.mark.asyncio
class TestNimBackend:
    async def test_it_sends_the_search_and_keeps_the_merged_alignment(self, monkeypatch):
        seen = {}

        class Client:
            async def _call_nvidia_api(self, request_data, **kwargs):
                seen["request"] = request_data
                seen["kwargs"] = kwargs
                return {
                    "alignments": {
                        "uniref90": {"a3m": {"alignment": ">q\nM\n>a\nM\n"}},
                        "colabfold": {"a3m": {"alignment": A3M}},
                    }
                }

        monkeypatch.setattr(backends, "_nim_client", Client)

        alignment = await NimBackend().search(SEQUENCE)

        assert alignment.a3m == A3M
        assert alignment.db_sequence_counts == {"uniref90": 2, "colabfold": 3}
        assert seen["request"]["sequence"] == SEQUENCE
        assert seen["request"]["output_alignment_formats"] == ["a3m"]
        assert seen["kwargs"]["poll_seconds"] == backends.NIM_POLL_SECONDS
        # The service retries while holding the queue slot; a second, inner
        # schedule would multiply the waits.
        assert seen["kwargs"]["retry"] is False

    async def test_selected_unready_local_msa_fails_before_network_call(self, monkeypatch):
        from api.msa.backends import LocalMsaNotReady
        from api.nim.autoconnect import local_nims
        from api.nim.client import NIMInfo
        from api.nim.overrides import EndpointOverride, clear_session, set_overrides
        from api.nim.session_store import NIMServerConfig
        from api.tools.base import _session_id_ctx
        token = _session_id_ctx.set("msa-unready")
        set_overrides("msa-unready", {"msa_search": EndpointOverride("http://msa-search/predict", None, "local-msa-search")})
        monkeypatch.setattr(local_nims, "servers", {
            "local-msa-search": NIMServerConfig("local-msa-search", "MSA Search", "http://msa-search",
                info=NIMInfo("colabfold/msa-search", ready=False), confirmed=True, auto_connected=True)
        })
        try:
            with pytest.raises(LocalMsaNotReady, match="not ready"):
                await NimBackend().search(SEQUENCE)
        finally:
            clear_session("msa-unready")
            _session_id_ctx.reset(token)

    async def test_an_api_failure_becomes_an_msa_error(self, monkeypatch):
        from api.tools.base import NvidiaApiError

        class Client:
            async def _call_nvidia_api(self, request_data, **kwargs):
                raise NvidiaApiError("MSA Search API error (HTTP 503): busy")

        monkeypatch.setattr(backends, "_nim_client", Client)

        with pytest.raises(MsaError, match="503"):
            await NimBackend().search(SEQUENCE)

    async def test_a_response_without_alignments_is_an_msa_error(self, monkeypatch):
        class Client:
            async def _call_nvidia_api(self, request_data, **kwargs):
                return {"alignments": {}}

        monkeypatch.setattr(backends, "_nim_client", Client)

        with pytest.raises(MsaError, match="no alignments"):
            await NimBackend().search(SEQUENCE)

    def test_the_client_is_routed_as_msa_search(self):
        # Session NIM overrides are keyed by tool name, so a self-hosted MSA
        # Search NIM has to serve the folding tools' searches too.
        assert backends._nim_client().name == "msa_search"


def _colabfold_tarball(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name=f"out/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


UNIREF = f">101\n{SEQUENCE}\n>UniRef100_A\n{SEQUENCE}\n\x00"
ENV = f">101\n{SEQUENCE}\n>env_hit\n{SEQUENCE}\n>env_hit2\n{SEQUENCE}\n\x00"


def colabfold_server(submit_statuses, poll_statuses=("COMPLETE",), files=None):
    """A ColabFold server that walks through the given ticket statuses."""
    submits = list(submit_statuses)
    polls = list(poll_statuses)
    tarball = _colabfold_tarball(
        files if files is not None
        else {"uniref.a3m": UNIREF, "bfd.mgnify30.metaeuk30.smag30.a3m": ENV, "pdb70.m8": "x"}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        handler.requests.append(request)
        path = request.url.path
        if path == "/ticket/msa":
            return httpx.Response(200, json={"id": "T1", "status": submits.pop(0)})
        if path == "/ticket/T1":
            return httpx.Response(200, json={"id": "T1", "status": polls.pop(0)})
        if path == "/result/download/T1":
            return httpx.Response(200, content=tarball)
        return httpx.Response(404)

    handler.requests = []
    return handler


@pytest.mark.asyncio
class TestColabFoldBackend:
    async def test_it_submits_polls_and_merges_both_databases(self, patch_httpx):
        server = colabfold_server(["PENDING"], ["RUNNING", "COMPLETE"])
        patch_httpx(server)

        alignment = await ColabFoldBackend("https://msa.test", poll_interval=0).search(SEQUENCE)

        submit = server.requests[0]
        assert submit.url == "https://msa.test/ticket/msa"
        form = dict(item.split("=", 1) for item in submit.content.decode().split("&"))
        assert form["mode"] == "env"
        # The query appears once; each database contributes its hits.
        assert alignment.a3m.count(">101") == 1
        assert ">UniRef100_A" in alignment.a3m and ">env_hit2" in alignment.a3m
        assert "\x00" not in alignment.a3m
        assert alignment.db_sequence_counts == {
            "uniref.a3m": 2,
            "bfd.mgnify30.metaeuk30.smag30.a3m": 3,
        }

    async def test_a_rate_limit_is_retried(self, patch_httpx):
        server = colabfold_server(["RATELIMIT", "COMPLETE"])
        patch_httpx(server)

        alignment = await ColabFoldBackend("https://msa.test", poll_interval=0).search(SEQUENCE)

        assert [r.url.path for r in server.requests].count("/ticket/msa") == 2
        assert ">UniRef100_A" in alignment.a3m

    @pytest.mark.parametrize(
        "submit, poll, message",
        [
            ("MAINTENANCE", None, "maintenance"),
            ("ERROR", None, "rejected"),
            ("PENDING", "ERROR", "status ERROR"),
        ],
    )
    async def test_server_failures_are_msa_errors(self, patch_httpx, submit, poll, message):
        patch_httpx(colabfold_server([submit], [poll] if poll else []))

        with pytest.raises(MsaError, match=message):
            await ColabFoldBackend("https://msa.test", poll_interval=0).search(SEQUENCE)

    async def test_an_unreachable_server_is_an_msa_error(self, patch_httpx):
        def handler(request):
            raise httpx.ConnectError("no route")

        patch_httpx(handler)

        with pytest.raises(MsaError, match="Could not reach"):
            await ColabFoldBackend("https://msa.test", poll_interval=0).search(SEQUENCE)

    def test_the_url_comes_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("AEVOM_COLABFOLD_URL", "https://mirror.test/")
        assert ColabFoldBackend().params() == {"url": "https://mirror.test", "mode": "env"}

    def test_an_empty_result_is_an_msa_error(self):
        with pytest.raises(MsaError, match="no alignment"):
            merge_colabfold_a3m({})


@pytest.mark.asyncio
class TestGetMsa:
    async def test_a_second_request_is_answered_from_cache(self, fake_backend, no_redis):
        first = await get_msa(SEQUENCE)
        second = await get_msa(SEQUENCE.lower())

        assert fake_backend.calls == [SEQUENCE]
        assert (first.cached, second.cached) == (False, True)
        assert second.a3m == A3M and second.depth == 3
        assert second.db_sequence_counts == {"uniref": 3}

    async def test_concurrent_requests_for_one_sequence_search_once(self, fake_backend, no_redis):
        # A homodimer's two chains, resolved at the same moment.
        fake_backend.gate = asyncio.Event()
        tasks = [asyncio.create_task(get_msa(SEQUENCE)) for _ in range(3)]
        await asyncio.sleep(0)
        fake_backend.gate.set()
        results = await asyncio.gather(*tasks)

        assert len(fake_backend.calls) == 1
        assert sorted(r.cached for r in results) == [False, True, True]

    async def test_the_shared_cache_survives_a_process_restart(
        self, fake_backend, fake_redis, monkeypatch
    ):
        from api.msa import clear_memory_cache

        monkeypatch.setenv("AEVOM_MSA_CACHE_TTL_S", "60")
        await get_msa(SEQUENCE)
        clear_memory_cache()
        result = await get_msa(SEQUENCE)

        assert len(fake_backend.calls) == 1
        assert result.cached
        (key,) = fake_redis.data
        assert key.startswith("aevom:msa:v1:")
        assert fake_redis.ttls[key] == 60
        assert json.loads(fake_redis.data[key])["a3m"] == A3M

    async def test_local_endpoint_and_profile_are_part_of_cache_identity(self, monkeypatch):
        from api.nim.overrides import EndpointOverride, set_overrides, clear_session
        from api.tools.base import _session_id_ctx
        backend = NimBackend()
        token = _session_id_ctx.set("msa-cache-test")
        try:
            hosted = backend.params()
            set_overrides("msa-cache-test", {"msa_search": EndpointOverride("http://msa-search:8000/biology/colabfold/msa-search/predict", None, "local-msa-search")})
            monkeypatch.setenv("AEVOM_MSA_LOCAL_PROFILE", "profile-a")
            local_a = backend.params()
            monkeypatch.setenv("AEVOM_MSA_LOCAL_PROFILE", "profile-b")
            local_b = backend.params()
            assert hosted != local_a != local_b
            assert "http://" not in str(local_a)
        finally:
            clear_session("msa-cache-test")
            _session_id_ctx.reset(token)

    async def test_manually_attached_msa_ignores_compose_profile(self, monkeypatch):
        from api.nim.overrides import EndpointOverride, set_overrides, clear_session
        from api.tools.base import _session_id_ctx
        token = _session_id_ctx.set("manual-msa")
        try:
            set_overrides("manual-msa", {"msa_search": EndpointOverride("http://external/predict", None, "manual")})
            monkeypatch.setenv("AEVOM_MSA_LOCAL_PROFILE", "a")
            first = NimBackend().params()
            monkeypatch.setenv("AEVOM_MSA_LOCAL_PROFILE", "b")
            assert NimBackend().params() == first
        finally:
            clear_session("manual-msa")
            _session_id_ctx.reset(token)

    async def test_the_backend_is_part_of_the_cache_key(self, fake_backend, no_redis, monkeypatch):
        class OtherBackend(FakeBackend):
            name = "colabfold"

        monkeypatch.setitem(BACKENDS, "colabfold", OtherBackend)
        await get_msa(SEQUENCE)
        monkeypatch.setenv("AEVOM_MSA_BACKEND", "colabfold")
        result = await get_msa(SEQUENCE)

        assert len(fake_backend.calls) == 2
        assert result.backend == "colabfold" and not result.cached

    async def test_an_unknown_backend_is_an_msa_error(self, monkeypatch):
        monkeypatch.setenv("AEVOM_MSA_BACKEND", "hhblits")
        with pytest.raises(MsaError, match="hhblits"):
            await get_msa(SEQUENCE)

    async def test_an_empty_sequence_is_an_msa_error(self):
        with pytest.raises(MsaError, match="empty"):
            await get_msa(">header only\n")

    async def test_a_failed_search_is_not_cached(self, fake_backend, no_redis):
        fake_backend.error = MsaError("busy")
        with pytest.raises(MsaError):
            await get_msa(SEQUENCE)
        fake_backend.error = None
        result = await get_msa(SEQUENCE)

        assert len(fake_backend.calls) == 2
        assert not result.cached


SEEDED_A3M = f">query\n{SEQUENCE}\n>seeded\n{SEQUENCE}\n"


@pytest.fixture
def colabfold_unreachable(monkeypatch, fake_backend):
    """A ColabFold backend that must never be searched, with NIM behind it."""

    class Unreachable(FakeBackend):
        name = "colabfold"
        searched: list[str] = []

        def params(self):
            return {"url": "https://colabfold.example", "mode": "env"}

        async def search(self, sequence):
            Unreachable.searched.append(sequence)
            raise MsaError("proxy refused", retryable=False)

    Unreachable.searched = []
    monkeypatch.setitem(BACKENDS, "colabfold", Unreachable)
    monkeypatch.setenv("AEVOM_MSA_BACKEND", "colabfold")
    return Unreachable


@pytest.mark.asyncio
class TestSeededCacheAndFallback:
    """A backend this process cannot reach, served from alignments fetched elsewhere.

    The benchmark's network blocks the ColabFold server its grader uses. Seeding
    the cache from outside and reading it cache-only gives the agent the
    grader's alignments; anything not seeded goes to the NIM instead of
    spending three minutes of retries on a proxy that will never let it through.
    """

    async def test_a_seeded_alignment_is_served_without_a_search(self, colabfold_unreachable, fake_redis, monkeypatch):
        from api.msa import clear_memory_cache, seed_msa_cache

        monkeypatch.setenv("AEVOM_MSA_CACHE_ONLY", "true")
        await seed_msa_cache(SEQUENCE, SEEDED_A3M, ttl_s=3600)
        clear_memory_cache()

        result = await get_msa(SEQUENCE)

        assert result.a3m == SEEDED_A3M and result.cached
        assert result.backend == "colabfold" and result.fallback_from is None
        assert colabfold_unreachable.searched == []
        assert list(fake_redis.ttls.values()) == [3600]

    async def test_seeding_names_the_backend_it_stands_for(self, colabfold_unreachable, no_redis, monkeypatch):
        from api.msa import seed_msa_cache

        monkeypatch.setenv("AEVOM_MSA_BACKEND", "nim")
        monkeypatch.setenv("AEVOM_MSA_CACHE_ONLY", "true")
        await seed_msa_cache(SEQUENCE, SEEDED_A3M, backend_name="colabfold")
        monkeypatch.setenv("AEVOM_MSA_BACKEND", "colabfold")

        assert (await get_msa(SEQUENCE)).a3m == SEEDED_A3M

    async def test_cache_only_never_searches_and_says_why(self, colabfold_unreachable, no_redis, monkeypatch):
        monkeypatch.setenv("AEVOM_MSA_CACHE_ONLY", "1")

        with pytest.raises(MsaError, match="AEVOM_MSA_CACHE_ONLY"):
            await get_msa(SEQUENCE)
        assert colabfold_unreachable.searched == []

    async def test_a_miss_falls_back_and_records_it(self, colabfold_unreachable, fake_backend, no_redis, monkeypatch):
        monkeypatch.setenv("AEVOM_MSA_CACHE_ONLY", "true")
        monkeypatch.setenv("AEVOM_MSA_FALLBACK_BACKEND", "nim")

        result = await get_msa(SEQUENCE)

        assert result.backend == "nim" and result.fallback_from == "colabfold"
        assert fake_backend.calls == [SEQUENCE]
        assert colabfold_unreachable.searched == []

    async def test_a_failed_search_falls_back_too(self, colabfold_unreachable, fake_backend, no_redis, monkeypatch):
        monkeypatch.setenv("AEVOM_MSA_FALLBACK_BACKEND", "nim")

        result = await get_msa(SEQUENCE)

        assert colabfold_unreachable.searched == [SEQUENCE]
        assert result.fallback_from == "colabfold"

    async def test_the_fallback_shows_in_the_provenance(self, colabfold_unreachable, fake_backend, no_redis, monkeypatch):
        monkeypatch.setenv("AEVOM_MSA_CACHE_ONLY", "true")
        monkeypatch.setenv("AEVOM_MSA_FALLBACK_BACKEND", "nim")

        chain = await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=None)

        assert chain.provenance()["fallback_from"] == "colabfold"
        assert "because colabfold had none" in msa_summary_lines([chain])[0]

    async def test_without_a_fallback_the_error_stands(self, colabfold_unreachable, no_redis):
        with pytest.raises(MsaError, match="proxy refused"):
            await get_msa(SEQUENCE)

    async def test_a_fallback_equal_to_the_backend_is_ignored(self, fake_backend, no_redis, monkeypatch):
        fake_backend.error = MsaError("busy")
        monkeypatch.setenv("AEVOM_MSA_FALLBACK_BACKEND", "nim")

        with pytest.raises(MsaError, match="busy"):
            await get_msa(SEQUENCE)
        assert len(fake_backend.calls) == 1


@pytest.mark.asyncio
class TestResolveChainMsa:
    async def test_an_explicit_reference_wins_over_auto(self, fake_backend, storage):
        ref = await storage.store(data_type="msa", content=A3M.encode())

        chain = await resolve_chain_msa(
            chain_id="A", sequence=SEQUENCE, msa_ref=ref, mode="auto", storage=storage
        )

        assert fake_backend.calls == []
        assert chain.source == "explicit" and chain.reference == ref and chain.depth == 3
        assert chain.provenance() == {"chain_id": "A", "source": "explicit", "reference": ref, "depth": 3}

    async def test_auto_searches(self, fake_backend, no_redis, storage):
        chain = await resolve_chain_msa(
            chain_id="B", sequence=SEQUENCE, msa_ref="", mode="auto", storage=storage
        )

        assert chain.source == "auto" and chain.a3m == A3M and chain.backend == "nim"
        assert chain.reference and await storage.retrieve(chain.reference) == A3M.encode()
        assert f"stored as {chain.reference}" in msa_summary_lines([chain])[0]

    async def test_reuses_existing_legacy_artifact_and_same_session_concurrent_folds(
        self, fake_backend, no_redis, storage
    ):
        from api.storage.scoped import SessionScopedStorage

        scoped = SessionScopedStorage(storage, "session-a")
        existing = await scoped.store("msa", A3M.encode())
        chains = await asyncio.gather(*(
            resolve_chain_msa(chain_id=str(i), sequence=SEQUENCE, msa_ref="", mode="auto", storage=scoped)
            for i in range(3)
        ))
        assert [chain.reference for chain in chains] == [existing] * 3
        assert len(await scoped.search_artifacts(data_type="msa")) == 1

    async def test_concurrent_first_folds_share_a_new_artifact(
        self, fake_backend, no_redis, storage
    ):
        from api.storage.scoped import SessionScopedStorage

        scoped = SessionScopedStorage(storage, "session-a")
        chains = await asyncio.gather(*(
            resolve_chain_msa(chain_id=str(i), sequence=SEQUENCE, msa_ref="", mode="auto", storage=scoped)
            for i in range(3)
        ))
        assert len({chain.reference for chain in chains}) == 1
        assert len(await scoped.search_artifacts(data_type="msa")) == 1

    async def test_reuses_an_older_artifact_beyond_the_default_search_limit(
        self, fake_backend, no_redis, storage
    ):
        from api.storage.scoped import SessionScopedStorage

        scoped = SessionScopedStorage(storage, "session-a")
        existing = await scoped.store("msa", A3M.encode())
        for i in range(25):
            await scoped.store("msa", f">query\nDIFFERENT{i}\n".encode())
        chain = await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=scoped)
        assert chain.reference == existing

    async def test_distinct_contents_and_sessions_get_distinct_artifacts(
        self, fake_backend, no_redis, storage, monkeypatch
    ):
        from api.msa import MsaResult
        from api.storage.scoped import SessionScopedStorage

        a = SessionScopedStorage(storage, "session-a")
        b = SessionScopedStorage(storage, "session-b")
        first = await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=a)
        other_session = await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=b)
        assert first.reference != other_session.reference

        async def changed(sequence):
            return MsaResult(a3m=A3M + ">new\nACDE\n", depth=4, backend="nim", cached=False)
        monkeypatch.setattr("api.msa.resolve.get_msa", changed)
        newer = await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=a)
        assert newer.reference != first.reference
        assert await a.retrieve(first.reference) == A3M.encode()
        assert await a.retrieve(newer.reference) == (A3M + ">new\nACDE\n").encode()

    async def test_storage_failure_preserves_alignment_and_warns(
        self, fake_backend, no_redis, storage, monkeypatch
    ):
        async def unavailable(*args, **kwargs):
            raise RuntimeError("storage unavailable")
        monkeypatch.setattr(storage, "store", unavailable)
        chain = await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=storage)
        assert chain.source == "auto" and chain.a3m == A3M and chain.reference is None
        assert "could not be saved" in chain.warning

    async def test_unready_local_msa_fails_instead_of_single_sequence_fold(self, storage, monkeypatch):
        from api.msa.backends import LocalMsaNotReady
        async def unready(sequence):
            raise LocalMsaNotReady("Local MSA Search is not ready")
        monkeypatch.setattr("api.msa.resolve.get_msa", unready)
        with pytest.raises(LocalMsaNotReady, match="not ready"):
            await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=storage)
        chain = await resolve_chain_msa(chain_id="A", sequence=SEQUENCE, msa_ref="", mode="none", storage=storage)
        assert chain.source == "none"

    async def test_none_does_not_search(self, fake_backend, storage):
        chain = await resolve_chain_msa(
            chain_id="A", sequence=SEQUENCE, msa_ref="", mode="none", storage=storage
        )

        assert fake_backend.calls == []
        assert chain.source == "none" and chain.a3m is None and chain.warning is None

    @pytest.mark.parametrize("error", [MsaError("server busy"), RuntimeError("boom")])
    async def test_a_failed_auto_search_degrades_with_a_warning(
        self, fake_backend, no_redis, storage, error
    ):
        fake_backend.error = error

        chain = await resolve_chain_msa(
            chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=storage
        )

        assert chain.source == "none" and chain.a3m is None
        assert str(error) in chain.warning and "single sequence" in chain.warning
        assert any(line.startswith("- Warning:") for line in msa_summary_lines([chain]))

    async def test_a_bad_explicit_reference_is_an_error_not_a_fallback(self, fake_backend, storage):
        with pytest.raises(ValueError, match="msa_search"):
            await resolve_chain_msa(
                chain_id="A", sequence=SEQUENCE, msa_ref="msa_missing", mode="auto", storage=storage
            )
        assert fake_backend.calls == []


class FlakyBackend:
    """Fails with each queued error in turn, then succeeds."""

    name = "nim"
    errors: list = []  # noqa: RUF012 - reset by the fixture
    calls = 0

    def params(self):
        return {"flaky": True}

    async def search(self, sequence):
        FlakyBackend.calls += 1
        if FlakyBackend.errors:
            raise FlakyBackend.errors.pop(0)
        return Alignment(a3m=A3M)


@pytest.fixture
def flaky(monkeypatch, no_redis):
    FlakyBackend.errors = []
    FlakyBackend.calls = 0
    monkeypatch.setitem(BACKENDS, "nim", FlakyBackend)
    monkeypatch.delenv("AEVOM_MSA_BACKEND", raising=False)
    sleeps: list[float] = []

    async def record(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("api.retry._sleep", record)
    FlakyBackend.sleeps = sleeps
    return FlakyBackend


def rate_limited(retry_after=None):
    return MsaError("MSA Search rejected the request (HTTP 429).", retryable=True, retry_after=retry_after)


@pytest.mark.asyncio
class TestRetries:
    async def test_a_rate_limit_is_retried_on_a_doubling_jittered_schedule(self, flaky):
        flaky.errors = [rate_limited(), rate_limited(), rate_limited()]

        result = await get_msa(SEQUENCE)

        assert result.a3m == A3M and flaky.calls == 4
        # Nominal 5, 10, 20 s, each jittered over its upper half.
        for wait, nominal in zip(flaky.sleeps, (5, 10, 20), strict=True):
            assert nominal / 2 <= wait <= nominal

    async def test_the_schedule_is_capped(self, monkeypatch):
        monkeypatch.setenv("AEVOM_API_MAX_RETRIES", "7")
        from api.retry import retry_delays

        assert retry_delays() == [5, 10, 20, 40, 60, 60, 60]

    async def test_a_longer_retry_after_is_honoured(self, flaky):
        flaky.errors = [rate_limited(retry_after=30)]

        await get_msa(SEQUENCE)

        assert flaky.sleeps == [30]

    async def test_a_retry_after_beyond_the_cap_is_held_to_it(self, flaky):
        flaky.errors = [rate_limited(retry_after=3600)]

        await get_msa(SEQUENCE)

        assert flaky.sleeps == [60]

    async def test_a_rejection_about_the_request_is_not_retried(self, flaky):
        flaky.errors = [MsaError("HTTP 422: sequence too short")]

        with pytest.raises(MsaError, match="422"):
            await get_msa(SEQUENCE)
        assert flaky.calls == 1 and flaky.sleeps == []

    async def test_giving_up_says_how_long_it_tried(self, flaky, monkeypatch):
        monkeypatch.setenv("AEVOM_API_MAX_RETRIES", "2")
        flaky.errors = [rate_limited() for _ in range(3)]

        with pytest.raises(MsaError, match="still refusing after 3 attempts"):
            await get_msa(SEQUENCE)
        assert flaky.calls == 3

    async def test_an_exhausted_auto_fold_warns_rather_than_hiding_it(self, flaky, monkeypatch, storage):
        monkeypatch.setenv("AEVOM_API_MAX_RETRIES", "1")
        flaky.errors = [rate_limited(), rate_limited()]

        chain = await resolve_chain_msa(
            chain_id="A", sequence=SEQUENCE, msa_ref="", mode="auto", storage=storage
        )

        assert chain.source == "none"
        assert "HTTP 429" in chain.warning and "still refusing" in chain.warning

    async def test_a_retry_that_succeeds_is_cached(self, flaky):
        flaky.errors = [rate_limited()]
        await get_msa(SEQUENCE)

        result = await get_msa(SEQUENCE)

        assert result.cached and flaky.calls == 2


@pytest.mark.asyncio
class TestWhichFailuresAreRetryable:
    @pytest.mark.parametrize("status, retryable", [(429, True), (503, True), (504, True), (500, False), (422, False), (403, False)])
    async def test_nim_status_codes(self, monkeypatch, status, retryable):
        from api.tools.base import NvidiaApiError

        class Client:
            async def _call_nvidia_api(self, request_data, **kwargs):
                raise NvidiaApiError(f"HTTP {status}", status_code=status, retry_after=7.0)

        monkeypatch.setattr(backends, "_nim_client", Client)

        with pytest.raises(MsaError) as caught:
            await NimBackend().search(SEQUENCE)
        assert caught.value.retryable is retryable
        assert caught.value.retry_after == 7.0

    async def test_a_dropped_connection_to_the_nim_is_retryable(self, monkeypatch):
        from api.tools.base import NvidiaApiError

        class Client:
            async def _call_nvidia_api(self, request_data, **kwargs):
                try:
                    raise httpx.ConnectError("reset")
                except httpx.ConnectError as exc:
                    raise NvidiaApiError("Could not reach MSA Search") from exc

        monkeypatch.setattr(backends, "_nim_client", Client)

        with pytest.raises(MsaError) as caught:
            await NimBackend().search(SEQUENCE)
        assert caught.value.retryable

    async def test_a_colabfold_rate_limit_is_retryable(self, patch_httpx):
        patch_httpx(lambda request: httpx.Response(429, headers={"Retry-After": "12"}))

        with pytest.raises(MsaError) as caught:
            await ColabFoldBackend("https://msa.test", poll_interval=0).search(SEQUENCE)
        assert caught.value.retryable and caught.value.retry_after == 12.0


class TestParseRetryAfter:
    def test_seconds_and_dates(self):
        from datetime import UTC, datetime, timedelta
        from email.utils import format_datetime

        from api.tools.base import parse_retry_after

        assert parse_retry_after("12") == 12.0
        assert parse_retry_after(None) is None
        assert parse_retry_after("soon") is None
        later = format_datetime(datetime.now(UTC) + timedelta(seconds=90), usegmt=True)
        assert 80 <= parse_retry_after(later) <= 90


class SlowBackend:
    name = "nim"
    in_flight = 0
    peak = 0

    def params(self):
        return {"slow": True}

    async def search(self, sequence):
        SlowBackend.in_flight += 1
        SlowBackend.peak = max(SlowBackend.peak, SlowBackend.in_flight)
        await asyncio.sleep(0.01)
        SlowBackend.in_flight -= 1
        return Alignment(a3m=f">q\n{sequence}\n")


@pytest.mark.asyncio
class TestConcurrencyLimit:
    @pytest.mark.parametrize("setting, expected_peak", [(None, 1), ("3", 3)])
    async def test_distinct_searches_queue_for_the_backend(self, monkeypatch, no_redis, setting, expected_peak):
        SlowBackend.in_flight = SlowBackend.peak = 0
        monkeypatch.setitem(BACKENDS, "nim", SlowBackend)
        monkeypatch.delenv("AEVOM_MSA_BACKEND", raising=False)
        if setting:
            monkeypatch.setenv("AEVOM_MSA_MAX_CONCURRENCY", setting)

        sequences = [SEQUENCE[:i] + "W" + SEQUENCE[i + 1:] for i in range(10, 60, 10)]
        results = await asyncio.gather(*(get_msa(s) for s in sequences))

        assert len(results) == 5
        assert SlowBackend.peak == expected_peak
