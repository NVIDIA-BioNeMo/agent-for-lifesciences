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

"""Record references into multi-record SDFs.

The contract: ``sdf_x:N`` reads exactly record N's original bytes through
every read path, is scoped like its file, and can never be written. The real
boundaries come from the RDKit service; here a fake indexer stands in for it,
so these tests pin the resolver, not the chemistry.
"""

import pytest

from api.storage import service as service_module
from api.storage.blobs import MemoryBlobs
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.records import (
    REFERENCE_PATTERN,
    MultiRecordError,
    retrieve_molecule,
    split_record_ref,
)
from api.storage.scoped import SessionScopedStorage
from api.storage.sdf_index import (
    MANIFEST_CACHE,
    SdfIndex,
    SdfIndexError,
    SdfIndexUnavailableError,
    manifest_csv,
    parse_manifest,
)
from api.storage.service import (
    ArtifactNotFoundError,
    DataStorageService,
    InvalidReferenceError,
    RecordIndexError,
    RecordIndexUnavailableError,
)

SESSION, OTHER = "sess_a", "sess_b"


def record_text(name: str) -> str:
    return f"{name}\n  fake\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n$$$$\n"


LIBRARY = (record_text("ethanol") + record_text("benzene") + record_text("aspirin")).encode()


class FakeIndexer:
    """Splits after each terminator line, the way SDMolSupplier does."""

    def __init__(self, fail: Exception | None = None):
        self.calls = 0
        self.fail = fail

    async def __call__(self, content: bytes) -> SdfIndex:
        self.calls += 1
        if self.fail:
            raise self.fail
        records, start = [], 0
        while start < len(content):
            end = content.find(b"$$$$\n", start)
            end = len(content) if end < 0 else end + 5
            name = content[start:end].split(b"\n", 1)[0].decode()
            records.append(
                {
                    "record": len(records) + 1,
                    "byte_start": start,
                    "byte_end": end,
                    "name": name,
                    "smiles": f"smiles-{name}",
                    "inchikey": f"KEY-{name}",
                    "properties": {"ID": name.upper()},
                }
            )
            start = end
        return SdfIndex(num_records=len(records), kind="library", records=records)


async def store_library(storage, content: bytes = LIBRARY) -> str:
    """Store a multi-record SDF already indexed, as an upload leaves it."""
    reference = await storage.store("sdf", content)
    index = await FakeIndexer()(content)
    if isinstance(storage, SessionScopedStorage):
        await storage.attach_record_index(reference, index)
    else:
        await storage.attach_record_index(reference, index, session_id=None)
    return reference


@pytest.fixture(autouse=True)
def clear_manifest_cache():
    MANIFEST_CACHE.clear()
    yield
    MANIFEST_CACHE.clear()


@pytest.fixture
def repo():
    return InMemoryDataArtifactRepository()


@pytest.fixture
def indexer():
    return FakeIndexer()


def scoped(repo, indexer, session=SESSION, blobs=None):
    return SessionScopedStorage(
        DataStorageService(repository=repo, blobs=blobs, sdf_indexer=indexer), session
    )


async def collect(chunks):
    return b"".join([c async for c in chunks])


class TestReferenceSyntax:
    def test_a_record_reference_splits_into_file_and_number(self):
        assert split_record_ref("sdf_ab12cd34:7") == ("sdf_ab12cd34", 7)
        assert split_record_ref("sdf_ab12cd34") == ("sdf_ab12cd34", None)

    @pytest.mark.parametrize("bad", ["sdf_ab12cd34:0", "sdf_ab12cd34:x", "pdb_ab12cd34:2"])
    def test_malformed_record_references_are_rejected(self, bad):
        with pytest.raises(ValueError):
            split_record_ref(bad)

    def test_the_shared_pattern_finds_record_references_whole(self):
        text = "dock sdf_ab12cd34:7 into pdb_00112233, then sdf_ab12cd34: done"
        assert REFERENCE_PATTERN.findall(text) == ["sdf_ab12cd34:7", "pdb_00112233", "sdf_ab12cd34"]

    def test_every_reference_scanner_keeps_the_record(self):
        from api.context.assembler import _refs_in
        from api.conversations.findings import _find_refs
        from api.tools.python_exec import DATA_REF_PATTERN

        text = "pose of sdf_ab12cd34:7"
        assert _find_refs({"ligand_ref": text}) == ["sdf_ab12cd34:7"]
        assert _refs_in(text) == ["sdf_ab12cd34:7"]
        assert DATA_REF_PATTERN.findall(f"aevom.load('{'sdf_ab12cd34:7'}')") == ["sdf_ab12cd34:7"]

    def test_sandbox_access_to_a_file_covers_its_records(self):
        from api.sandbox.session import SandboxSession

        session = SandboxSession(id="t", allowed_refs={"sdf_ab12cd34"})
        assert session.is_ref_allowed("sdf_ab12cd34")
        assert session.is_ref_allowed("sdf_ab12cd34:12")
        assert not session.is_ref_allowed("sdf_ab12cd34:x")
        assert not session.is_ref_allowed("sdf_ffffffff:1")
        assert SandboxSession(id="t", allowed_refs={"sdf_ab12cd34:2"}).is_ref_allowed("sdf_ab12cd34:2")
        assert not SandboxSession(id="t", allowed_refs={"sdf_ab12cd34:2"}).is_ref_allowed("sdf_ab12cd34")


@pytest.mark.asyncio
class TestRecordReads:
    async def test_a_record_reads_back_its_original_bytes(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)

        assert await storage.retrieve(f"{ref}:2") == record_text("benzene").encode()
        content, metadata = await storage.retrieve_with_metadata(f"{ref}:3")
        assert content == record_text("aspirin").encode()
        assert metadata["parent_ref"] == ref
        assert metadata["record"] == 3
        assert metadata["name"] == "aspirin"
        assert metadata["ID"] == "ASPIRIN"
        assert "byte_start" not in metadata

    async def test_stat_and_ranged_streams_are_relative_to_the_record(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)
        expected = record_text("benzene").encode()

        size, data_type = await storage.stat(f"{ref}:2")
        assert (size, data_type) == (len(expected), "sdf")
        chunks, total, _ = await storage.open_stream(f"{ref}:2")
        assert (await collect(chunks), total) == (expected, len(expected))
        chunks, _, _ = await storage.open_stream(f"{ref}:2", byte_range=(0, 6))
        assert await collect(chunks) == expected[:7]

    async def test_exists_follows_the_record_count(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)
        assert await storage.exists(f"{ref}:3")
        assert not await storage.exists(f"{ref}:4")
        assert not await storage.exists(f"{ref}:0")

    async def test_a_record_past_the_end_is_not_found(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)
        with pytest.raises(ArtifactNotFoundError, match="has 3 records"):
            await storage.retrieve(f"{ref}:9")

    async def test_another_sessions_file_has_no_visible_records(self, repo, indexer):
        ref = await scoped(repo, indexer).store("sdf", LIBRARY)
        other = scoped(repo, indexer, session=OTHER)
        with pytest.raises(ArtifactNotFoundError):
            await other.retrieve(f"{ref}:1")
        assert not await other.exists(f"{ref}:1")

    async def test_record_one_of_a_single_record_file_is_the_whole_file(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", record_text("solo").encode())
        assert await storage.retrieve(f"{ref}:1") == record_text("solo").encode()
        assert (await repo.get(ref)).metadata_json["num_records"] == 1

    async def test_a_blob_backed_file_is_sliced_by_range(self, repo, indexer, monkeypatch):
        monkeypatch.setattr(service_module, "BLOB_MIN_BYTES", 10)
        storage = scoped(repo, indexer, blobs=MemoryBlobs())
        ref = await storage.store("sdf", LIBRARY)
        assert (await repo.get(ref)).storage_uri
        assert await storage.retrieve(f"{ref}:2") == record_text("benzene").encode()


@pytest.mark.asyncio
class TestIndexing:
    async def test_the_file_is_indexed_once_then_served_from_its_manifest(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)

        await storage.retrieve(f"{ref}:1")
        await storage.retrieve(f"{ref}:2")
        assert indexer.calls == 1

        metadata = (await repo.get(ref)).metadata_json
        assert metadata["num_records"] == 3
        manifest = await repo.get(metadata["manifest_ref"])
        assert manifest.data_type == "csv"
        assert manifest.metadata_json["parent_ref"] == ref
        rows = parse_manifest(manifest.content)
        assert [row["ref"] for row in rows] == [f"{ref}:1", f"{ref}:2", f"{ref}:3"]

        # A cold cache reads the stored manifest instead of re-indexing.
        MANIFEST_CACHE.clear()
        assert await storage.retrieve(f"{ref}:3") == record_text("aspirin").encode()
        assert indexer.calls == 1

    async def test_a_manifest_that_names_another_file_is_ignored(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)
        index = await FakeIndexer()(LIBRARY)
        forged = await storage.store("csv", manifest_csv("sdf_ffffffff", index), {"parent_ref": "sdf_ffffffff"})
        await repo.update_metadata(ref, {"manifest_ref": forged, "num_records": 3})

        assert await storage.retrieve(f"{ref}:2") == record_text("benzene").encode()
        assert indexer.calls == 1

    async def test_record_summary_indexes_an_unindexed_file(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)
        summary = await storage.record_summary(ref)
        assert summary["num_records"] == 3
        assert summary["kind"] == "library"
        assert summary["manifest_ref"]
        assert await storage.record_summary(f"{ref}:2") == {"num_records": 1, "kind": None, "manifest_ref": None}

    async def test_an_unreachable_indexer_says_to_retry(self, repo):
        storage = scoped(repo, FakeIndexer(fail=SdfIndexUnavailableError("down")))
        ref = await storage.store("sdf", LIBRARY)
        with pytest.raises(RecordIndexUnavailableError, match="Try again"):
            await storage.retrieve(f"{ref}:1")

    async def test_an_unreadable_file_is_reported(self, repo):
        storage = scoped(repo, FakeIndexer(fail=SdfIndexError("not an SDF")))
        ref = await storage.store("sdf", LIBRARY)
        with pytest.raises(RecordIndexError, match="not an SDF"):
            await storage.retrieve(f"{ref}:1")

    async def test_only_sdf_files_have_records(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("pdb", b"ATOM")
        with pytest.raises(InvalidReferenceError):
            await storage.retrieve(f"{ref}:1")


@pytest.mark.asyncio
class TestIndexClient:
    """How the RDKit service's answers become an index or an error."""

    @pytest.fixture
    def respond(self, monkeypatch):
        import httpx

        from api.storage import sdf_index

        real_client = httpx.AsyncClient

        def install(handler):
            monkeypatch.setattr(
                sdf_index.httpx,
                "AsyncClient",
                lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
            )

        return install

    async def test_a_successful_answer_is_an_index(self, respond):
        import httpx

        from api.storage.sdf_index import index_sdf

        body = {"success": True, "num_records": 1, "kind": "library", "records": [{"record": 1}]}
        respond(lambda request: httpx.Response(200, json=body))
        index = await index_sdf(b"x")
        assert (index.num_records, index.kind) == (1, "library")

    @pytest.mark.parametrize("status", [404, 405, 500, 503])
    async def test_a_missing_or_failing_service_is_unavailable_not_a_bad_file(self, respond, status):
        import httpx

        from api.storage.sdf_index import index_sdf

        respond(lambda request: httpx.Response(status, json={"detail": "Not Found"}))
        with pytest.raises(SdfIndexUnavailableError):
            await index_sdf(b"x")

    async def test_an_unreachable_service_is_unavailable(self, respond):
        import httpx

        from api.storage.sdf_index import index_sdf

        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        respond(refuse)
        with pytest.raises(SdfIndexUnavailableError):
            await index_sdf(b"x")

    async def test_an_unreadable_file_or_too_many_records_is_a_file_error(self, respond):
        import httpx

        from api.storage.sdf_index import index_sdf

        respond(lambda request: httpx.Response(200, json={"success": False, "error": "not an SDF"}))
        with pytest.raises(SdfIndexError, match="not an SDF") as exc:
            await index_sdf(b"x")
        assert not isinstance(exc.value, SdfIndexUnavailableError)

        respond(lambda request: httpx.Response(413, json={"detail": "over the 100000 record limit"}))
        with pytest.raises(SdfIndexError, match="record limit"):
            await index_sdf(b"x")

    async def test_comma_separated_rdkit_urls_are_split_and_fail_over(
        self, respond, monkeypatch
    ):
        import httpx

        from api.storage import sdf_index

        monkeypatch.setenv(
            "RDKIT_SERVICE_URL",
            "http://10.52.51.198:8010, http://10.52.51.199:8010/",
        )
        seen_urls: list[str] = []
        body = {
            "success": True,
            "num_records": 1,
            "kind": "single",
            "records": [{"record": 1}],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            # First endpoint fails, second succeeds -> must fail over cleanly
            if len(seen_urls) == 1:
                raise httpx.ConnectError("node busy", request=request)
            return httpx.Response(200, json=body)

        respond(handler)
        index = await sdf_index.index_sdf(b"x")
        assert index.num_records == 1
        assert len(seen_urls) == 2
        assert set(seen_urls) == {
            "http://10.52.51.198:8010/sdf-records",
            "http://10.52.51.199:8010/sdf-records",
        }


@pytest.mark.asyncio
class TestWritesAreRefused:
    async def test_a_record_cannot_be_deleted(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)
        with pytest.raises(InvalidReferenceError, match="delete the file"):
            await storage.delete(f"{ref}:1")
        assert await storage.exists(ref)


@pytest.mark.asyncio
class TestRetrieveMolecule:
    async def test_a_multi_record_file_is_refused_with_directions(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("sdf", LIBRARY)
        with pytest.raises(MultiRecordError) as exc:
            await retrieve_molecule(storage, ref)
        message = str(exc.value)
        assert f"{ref}:N (1-3)" in message
        assert (await repo.get(ref)).metadata_json["manifest_ref"] in message

    async def test_a_record_and_a_single_molecule_pass(self, repo, indexer):
        storage = scoped(repo, indexer)
        library = await storage.store("sdf", LIBRARY)
        solo = await storage.store("sdf", record_text("solo").encode())
        assert await retrieve_molecule(storage, f"{library}:2") == record_text("benzene").encode()
        assert await retrieve_molecule(storage, solo) == record_text("solo").encode()

    async def test_other_types_are_not_inspected(self, repo, indexer):
        storage = scoped(repo, indexer)
        ref = await storage.store("smiles", b"CCO")
        assert await retrieve_molecule(storage, ref) == b"CCO"
        assert indexer.calls == 0

    async def test_an_indexer_outage_lets_the_file_through(self, repo):
        storage = scoped(repo, FakeIndexer(fail=SdfIndexUnavailableError("down")))
        ref = await storage.store("sdf", LIBRARY)
        assert await retrieve_molecule(storage, ref) == LIBRARY
