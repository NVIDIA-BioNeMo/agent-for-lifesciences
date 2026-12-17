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

"""Tests for choosing the docking engine from the environment.

`AEVOM_DOCKING_ENGINE` names the engine in the same vocabulary `/info` already
reports. `VINA_GPU` is the name it replaces, and it is actively misleading:
Vina-GPU 2.1 was removed in Feb 2026 after it crashed compiling OpenCL kernels,
and Uni-Dock took its place without the variable being renamed. So `VINA_GPU=true`
has since enabled an engine whose name does not appear in the variable, and
there is no Vina-GPU to turn on.

What these pin is that the old name keeps working -- a cluster or an in-flight
SLURM job with the old override must not break on this rename -- while saying
what to set instead.
"""

from pathlib import Path

import pytest

from app.docking import (
    DOCKING_ENGINES,
    resolve_docking_engine,
    verify_docking_engine,
)


class TestTheExplicitName:
    def test_unidock(self):
        assert resolve_docking_engine({"AEVOM_DOCKING_ENGINE": "unidock"}) == (
            "unidock",
            None,
        )

    def test_vina(self):
        assert resolve_docking_engine({"AEVOM_DOCKING_ENGINE": "vina"}) == (
            "vina",
            None,
        )

    def test_case_and_whitespace_are_forgiven(self):
        # These arrive from YAML, Helm values and shell exports, where a stray
        # capital or a trailing space is not a decision anybody made.
        engine, warning = resolve_docking_engine(
            {"AEVOM_DOCKING_ENGINE": "  UniDock \n"}
        )
        assert (engine, warning) == ("unidock", None)

    def test_an_unknown_engine_falls_back_to_cpu_and_says_so(self):
        # Falling back rather than raising, because the alternative is a service
        # that will not start over a typo in a config -- and CPU Vina is in
        # every image, so the fallback always exists.
        engine, warning = resolve_docking_engine(
            {"AEVOM_DOCKING_ENGINE": "autodock-gpu"}
        )
        assert engine == "vina"
        assert "autodock-gpu" in warning
        assert "unidock" in warning

    def test_the_vocabulary_matches_what_info_reports(self):
        assert set(DOCKING_ENGINES) == {"unidock", "vina"}


class TestTheDeprecatedAlias:
    @pytest.mark.parametrize("value", ["true", "TRUE", " True "])
    def test_true_selects_unidock(self, value):
        engine, warning = resolve_docking_engine({"VINA_GPU": value})
        assert engine == "unidock"
        assert warning

    @pytest.mark.parametrize("value", ["false", "FALSE", "0", "no", ""])
    def test_anything_else_selects_cpu_vina(self, value):
        # The old variable was a boolean read as `== "true"`, so every other
        # value meant CPU. Keeping that exactly is the point of an alias.
        engine, _warning = resolve_docking_engine({"VINA_GPU": value})
        assert engine == "vina"

    def test_the_warning_names_the_replacement_to_set(self):
        _engine, warning = resolve_docking_engine({"VINA_GPU": "true"})
        assert "AEVOM_DOCKING_ENGINE=unidock" in warning
        assert "deprecated" in warning

    def test_the_warning_explains_why_the_old_name_lies(self):
        _engine, warning = resolve_docking_engine({"VINA_GPU": "true"})
        assert "Uni-Dock" in warning

    def test_even_false_warns(self):
        # The variable is wrong whichever way it is set, and a deployment
        # pinning it to false is still pinning a name that means nothing.
        _engine, warning = resolve_docking_engine({"VINA_GPU": "false"})
        assert warning
        assert "AEVOM_DOCKING_ENGINE=vina" in warning


class TestPrecedenceAndDefault:
    def test_the_explicit_name_wins(self):
        engine, warning = resolve_docking_engine(
            {"AEVOM_DOCKING_ENGINE": "vina", "VINA_GPU": "true"}
        )
        assert engine == "vina"
        # No warning: the deployment has already migrated, and the stale
        # variable alongside it is not worth a line in every log.
        assert warning is None

    def test_the_images_must_not_bake_the_new_name(self):
        """The precedence above is only safe if no image sets the new name.

        Caught by running it: with `ENV AEVOM_DOCKING_ENGINE=vina` baked into
        the image, an operator passing the deprecated `VINA_GPU=true` is
        outranked by the image and silently gets CPU Vina -- the exact breakage
        the alias exists to prevent. The Dockerfile therefore sets neither
        variable and leaves the default to this module.
        """
        dockerfile = (
            Path(__file__).resolve().parent.parent / "Dockerfile"
        ).read_text()
        baked = [
            line
            for line in dockerfile.splitlines()
            if line.strip().startswith("ENV") and "AEVOM_DOCKING_ENGINE" in line
        ]
        assert not baked, (
            "services/vina/Dockerfile bakes AEVOM_DOCKING_ENGINE, which "
            f"overrides a deployment's VINA_GPU: {baked}"
        )

    def test_nothing_set_is_cpu_vina_and_silent(self):
        # The default this has always had. A rename that changed it would be a
        # behaviour change wearing a rename's clothes.
        assert resolve_docking_engine({}) == ("vina", None)


class TestAskingForAnEngineTheImageDoesNotHave:
    """`unidock` only works on the gpu-final image, and nothing enforces that.

    Without this check the mismatch surfaces as an exec failure deep inside a
    docking call, which reads like a docking problem rather than a config one.
    """

    def test_unidock_without_the_binary_falls_back_to_cpu(self):
        engine, warning = verify_docking_engine(
            "unidock", "/usr/local/bin/unidock", exists=lambda _p: False
        )
        assert engine == "vina"
        assert "falling back to CPU Vina" in warning

    def test_the_warning_says_which_image_to_use(self):
        _engine, warning = verify_docking_engine(
            "unidock", "/usr/local/bin/unidock", exists=lambda _p: False
        )
        assert "docker-compose.gpu.yml" in warning
        assert "/usr/local/bin/unidock" in warning

    def test_unidock_with_the_binary_and_a_gpu_is_left_alone(self):
        assert verify_docking_engine(
            "unidock",
            "/usr/local/bin/unidock",
            exists=lambda _p: True,
            has_gpu=lambda: True,
        ) == ("unidock", None)

    def test_unidock_without_a_gpu_falls_back_to_cpu(self):
        # A search goes through --gpu_batch, which fails with
        # cudaErrorNoDevice on a GPU image started without --gpus.
        engine, warning = verify_docking_engine(
            "unidock",
            "/usr/local/bin/unidock",
            exists=lambda _p: True,
            has_gpu=lambda: False,
        )
        assert engine == "vina"
        assert "no GPU" in warning

    def test_cpu_vina_is_never_second_guessed(self):
        # CPU Vina ships in every image, so its binary is not worth checking
        # here -- and a missing `vina` is a broken image, not a misconfiguration.
        assert verify_docking_engine(
            "vina", "/usr/local/bin/unidock", exists=lambda _p: False
        ) == ("vina", None)


class TestCheckGpuAvailable:
    def test_retries_on_timeout_and_uses_lightweight_list_flag(self):
        import subprocess
        from types import SimpleNamespace

        from app.docking import check_gpu_available

        calls = []
        sleeps = []

        def flaky_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if len(calls) < 2:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
            return SimpleNamespace(returncode=0, stdout=b"GPU 0: NVIDIA H100\n")

        assert (
            check_gpu_available(
                timeout=20, attempts=3, run=flaky_run, sleep=sleeps.append
            )
            is True
        )
        assert len(calls) == 2
        assert calls[0][0] == ["nvidia-smi", "-L"]
        assert calls[0][1]["timeout"] == 20
        assert sleeps == [0.5]

    def test_missing_binary_returns_false_without_retrying(self):
        from app.docking import check_gpu_available

        calls = []

        def missing_run(cmd, **kwargs):
            calls.append(cmd)
            raise FileNotFoundError("nvidia-smi")

        assert check_gpu_available(attempts=3, run=missing_run, sleep=lambda _: None) is False
        assert len(calls) == 1

    def test_nonzero_exit_returns_false_without_retrying(self):
        from types import SimpleNamespace
        from app.docking import check_gpu_available

        calls = []

        def no_gpu_run(cmd, **kwargs):
            calls.append(cmd)
            return SimpleNamespace(returncode=9, stdout=b"")

        assert check_gpu_available(attempts=3, run=no_gpu_run, sleep=lambda _: None) is False
        assert len(calls) == 1

    def test_exhausted_timeouts_return_false(self):
        import subprocess
        from app.docking import check_gpu_available

        calls = []
        sleeps = []

        def stuck_run(cmd, **kwargs):
            calls.append(cmd)
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

        assert (
            check_gpu_available(
                timeout=15, attempts=3, run=stuck_run, sleep=sleeps.append
            )
            is False
        )
        assert len(calls) == 3
        assert sleeps == [0.5, 1.0]
