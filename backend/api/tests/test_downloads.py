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

"""The download allowlist: which artifacts leave Aevom as files, and named how."""

import pytest

from api.storage import ArtifactNotFoundError
from api.storage.downloads import (
    MAX_FILENAME_CHARS,
    DownloadFormat,
    NotDownloadableError,
    download_config,
    download_filename,
    download_format,
    fasta_header,
    fasta_wrap,
    resolve_download,
)
from api.storage.blobs import MemoryBlobs
from api.storage.memory import InMemoryDataArtifactRepository
from api.storage.scoped import SessionScopedStorage
from api.storage.sdf_index import SdfIndex
from api.storage.service import DataStorageService

TWO_RECORD_SDF = (
    b"first\n     RDKit          3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n"
    b"    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    b"M  END\n$$$$\n"
    b"second\n     RDKit          3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n"
    b"    1.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n"
    b"M  END\n$$$$\n"
)


@pytest.mark.parametrize(
    "data_type,extension",
    [
        ("sdf", "sdf"),
        ("mol", "mol"),
        ("mol2", "mol2"),
        ("pdbqt", "pdbqt"),
        ("smiles", "smi"),
        ("pdb", "pdb"),
        ("mmcif", "cif"),
        ("pdbx", "cif"),
        ("cif", "cif"),
        ("annotated_cif", "cif"),
        ("fasta", "fasta"),
        ("sequence", "fasta"),
        ("dna", "fasta"),
        ("rna", "fasta"),
        ("msa", "a3m"),
        ("csv", "csv"),
        ("json", "json"),
        ("dcd", "dcd"),
        ("xtc", "xtc"),
    ],
)
def test_each_scientific_type_has_its_conventional_extension(data_type, extension):
    assert download_format(data_type).extension == extension


@pytest.mark.parametrize(
    "data_type",
    ["text", "skill_file", "array", "png", "safe", "openmm_state", "selection", "design_spec", "pharmacophore", "nonsense"],
)
def test_types_without_a_portable_format_are_refused(data_type):
    assert download_format(data_type) is None


class TestText:
    def test_a_ligandscout_export_downloads_as_pml(self):
        fmt = download_format("text", {"format": "pml"})
        assert fmt == DownloadFormat("pml", "application/xml")

    def test_any_other_text_is_refused(self):
        assert download_format("text", {"format": "markdown"}) is None
        assert download_format("text", {}) is None
        assert download_format("text", None) is None


class TestAlignments:
    def test_stockholm_and_clustal_keep_their_own_extensions(self):
        assert download_format("msa", {}, b"# STOCKHOLM 1.0\n").extension == "sto"
        assert download_format("msa", {}, b"#STOCKHOLM 1.0\n").extension == "sto"
        assert download_format("msa", {}, b"CLUSTAL W (1.83)\n").extension == "aln"

    def test_anything_else_is_a3m(self):
        assert download_format("msa", {}, b">query\nMKV\n").extension == "a3m"


def test_the_published_config_matches_the_rule():
    config = download_config()
    assert config["types"]["sdf"] == "sdf"
    assert config["types"]["mmcif"] == "cif"
    assert "text" not in config["types"]
    assert config["text_formats"] == {"pml": "pml"}
    for data_type, extension in config["types"].items():
        assert download_format(data_type).extension == extension


class TestFilenames:
    SDF = DownloadFormat("sdf", "chemical/x-mdl-sdfile")

    def test_description_then_reference(self):
        name = download_filename("sdf_ab12cd34", "Aspirin 3D structure", {}, self.SDF)
        assert name == "Aspirin_3D_structure_sdf_ab12cd34.sdf"

    def test_a_record_reference_loses_its_colon(self):
        name = download_filename("sdf_ab12cd34:7", None, {"name": "CHEMBL25"}, self.SDF)
        assert name == "CHEMBL25_sdf_ab12cd34_7.sdf"

    def test_no_label_is_just_the_reference(self):
        assert download_filename("sdf_ab12cd34", None, {}, self.SDF) == "sdf_ab12cd34.sdf"

    def test_path_and_quote_characters_cannot_survive(self):
        name = download_filename("sdf_ab12cd34", 'x"; ../../etc/passwd\r\n', {}, self.SDF)
        assert "/" not in name and '"' not in name and "\n" not in name and ".." not in name
        assert name.endswith("_sdf_ab12cd34.sdf")

    def test_a_stem_overrides_the_description(self):
        name = download_filename("sdf_ab12cd34", "Aspirin", {}, self.SDF, stem="best hit")
        assert name == "best_hit_sdf_ab12cd34.sdf"

    def test_a_stem_naming_the_reference_is_not_doubled(self):
        name = download_filename("sdf_ab12cd34", None, {}, self.SDF, stem="top_sdf_ab12cd34")
        assert name == "top_sdf_ab12cd34.sdf"

    def test_long_names_are_capped_and_keep_their_extension(self):
        name = download_filename("sdf_ab12cd34", "x" * 500, {}, self.SDF)
        assert len(name) <= MAX_FILENAME_CHARS
        assert name.endswith(".sdf")


class TestFasta:
    def test_a_bare_sequence_gains_a_header_and_wraps_at_sixty(self):
        sequence = "M" * 130
        wrapped = fasta_wrap(sequence.encode(), ">sequence_ab EGFR").decode()
        lines = wrapped.splitlines()
        assert lines[0] == ">sequence_ab EGFR"
        assert [len(line) for line in lines[1:]] == [60, 60, 10]
        assert wrapped.endswith("\n")

    def test_whitespace_inside_the_sequence_is_dropped(self):
        assert fasta_wrap(b"MK V\nLA\n", ">s").decode() == ">s\nMKVLA\n"

    def test_existing_fasta_is_returned_unchanged(self):
        content = b">already\nMKV\n"
        assert fasta_wrap(content, ">ignored") is content

    def test_the_header_names_the_reference_and_what_it_is(self):
        assert fasta_header("sequence_ab", "EGFR  kinase\ndomain", {}) == ">sequence_ab EGFR kinase domain"
        assert fasta_header("sequence_ab", None, {"gene_name": "EGFR"}) == ">sequence_ab EGFR"
        assert fasta_header("sequence_ab", None, {}) == ">sequence_ab"


@pytest.fixture
def service():
    return DataStorageService(repository=InMemoryDataArtifactRepository(), blobs=MemoryBlobs())


async def store_two_records(storage) -> str:
    """Store TWO_RECORD_SDF indexed, as an upload with RDKit reachable leaves it."""
    reference = await storage.store("sdf", TWO_RECORD_SDF)
    records, start = [], 0
    for number, name in enumerate(("first", "second"), start=1):
        end = TWO_RECORD_SDF.index(b"$$$$\n", start) + 5
        records.append({"record": number, "byte_start": start, "byte_end": end, "name": name})
        start = end
    await storage.attach_record_index(reference, SdfIndex(num_records=2, kind="library", records=records))
    return reference


@pytest.mark.asyncio
class TestResolve:
    async def test_a_structure_resolves_with_its_filename(self, service):
        storage = SessionScopedStorage(service, "sess_a")
        ref = await storage.store("pdb", b"ATOM      1", description="EGFR kinase")
        resolved = await resolve_download(storage, ref)
        assert resolved.format.extension == "pdb"
        assert resolved.filename == f"EGFR_kinase_{ref}.pdb"

    async def test_one_record_of_an_sdf_is_named_after_that_record(self, service):
        storage = SessionScopedStorage(service, "sess_a")
        ref = await store_two_records(storage)
        resolved = await resolve_download(storage, f"{ref}:2")
        assert resolved.format.extension == "sdf"
        assert resolved.filename == f"second_{ref}_2.sdf"

    async def test_a_stockholm_alignment_is_sniffed(self, service):
        storage = SessionScopedStorage(service, "sess_a")
        ref = await storage.store("msa", b"# STOCKHOLM 1.0\nq MKV\n//\n")
        assert (await resolve_download(storage, ref)).format.extension == "sto"

    async def test_plain_text_is_not_downloadable(self, service):
        storage = SessionScopedStorage(service, "sess_a")
        ref = await storage.store("text", b"notes")
        with pytest.raises(NotDownloadableError, match="Downloadable types"):
            await resolve_download(storage, ref)

    async def test_another_sessions_artifact_is_not_found(self, service):
        ref = await SessionScopedStorage(service, "sess_b").store("pdb", b"ATOM")
        with pytest.raises(ArtifactNotFoundError):
            await resolve_download(SessionScopedStorage(service, "sess_a"), ref)
