# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the build script's real header lookup against both backend layouts."""
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "conformer_worker" / "build_env.sh"


def lookup(root):
    # Isolate the shell function without running environment creation or CUDA
    # compilation. Execute its actual implementation, not a Python substitute.
    script = SCRIPT.read_text()
    start = script.index("find_generated_versions_header() {")
    end = script.index("\n}\n", start) + 3
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c",
         script[start:end] + '\nfind_generated_versions_header "$1"',
         "header-lookup-test", str(root)],
        capture_output=True, text=True,
    )


def header(root, relative):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// generated RDKit version header\n")
    return path


@pytest.mark.parametrize("directory", [
    "_skbuild/linux-aarch64-3.11/cmake-build",
    "_skbuild/linux-x86_64-3.11/cmake-build",
    "build/temp.linux-aarch64-cpython-311/_skbuild",
    "build/temp.linux-x86_64-cpython-311/_skbuild",
])
def test_finds_generated_header_in_classic_and_setuptools_layouts(tmp_path, directory):
    root = tmp_path / "source with spaces"
    expected = header(root, directory + "/native/versions.h")
    # A checked-in or unrelated build header must not satisfy the ABI check.
    header(root, "src/versions.h")
    header(root, "build/unrelated/versions.h")
    result = lookup(root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


def test_missing_build_directory_is_an_explicit_failure(tmp_path):
    result = lookup(tmp_path)
    assert result.returncode != 0
    assert "found 0" in result.stderr
    assert not result.stdout


def test_unrelated_header_cannot_replace_missing_generated_header(tmp_path):
    header(tmp_path, "src/versions.h")
    header(tmp_path, "build/unrelated/versions.h")
    result = lookup(tmp_path)
    assert result.returncode != 0
    assert "found 0" in result.stderr


def test_multiple_generated_headers_are_rejected(tmp_path):
    header(tmp_path, "_skbuild/linux-aarch64-3.11/cmake-build/native/versions.h")
    header(tmp_path, "build/temp.linux-aarch64-cpython-311/_skbuild/native/versions.h")
    result = lookup(tmp_path)
    assert result.returncode != 0
    assert "found 2" in result.stderr
    assert not result.stdout
