# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks opt-in flags and Compose wiring without starting containers."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class NIMConfigurationTests(unittest.TestCase):
    def test_make_flags_respect_dotenv_environment_and_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            shutil.copy(ROOT / "scripts/nim-flag.py", root / "scripts/nim-flag.py")
            shutil.copy(ROOT / "Makefile", root / "Makefile")
            (root / ".env").write_text('RFD4=1\nBOLTZ2="1"\nOPENFOLD3=0 # optional\n')
            env = os.environ.copy()
            for key in ("RFD4", "BOLTZ2", "OPENFOLD3"):
                env.pop(key, None)
            target = "print-nim:;@echo $(RFD4),$(BOLTZ2),$(OPENFOLD3)"

            def flags(*args, env=env):
                return subprocess.check_output(
                    ["make", "-s", "--eval", target, "print-nim", *args],
                    cwd=root, env=env, text=True,
                ).strip()

            self.assertEqual(flags(), "1,1,0")
            self.assertEqual(flags(env={**env, "RFD4": "0"}), "0,1,0")
            self.assertEqual(flags("RFD4=1", env={**env, "RFD4": "0"}), "1,1,0")
            exported = subprocess.check_output(
                ["make", "-s", "--eval", "print-env:;@echo $$RFD4,$$BOLTZ2,$$OPENFOLD3",
                 "print-env", "OPENFOLD3=1"], cwd=root, env=env, text=True,
            ).strip()
            self.assertEqual(exported, "1,1,1")
            (root / ".env").write_text("RFD4=$(touch should-not-run)\n")
            self.assertEqual(flags(), "0,0,0")
            self.assertFalse((root / "should-not-run").exists())

    @unittest.skipUnless(shutil.which("docker"), "Docker Compose is unavailable")
    def test_selected_profiles_and_backend_share_project_network(self):
        env = {**os.environ, "RFD4": "1", "BOLTZ2": "0", "OPENFOLD3": "1"}
        command = ["docker", "compose", "--env-file", "/dev/null", "-f", "docker-compose.yml",
                   "-f", "docker-compose.nims.yml", "--profile", "rfd4", "--profile", "openfold3",
                   "config", "--format", "json"]
        config = json.loads(subprocess.check_output(command, cwd=ROOT, env=env, text=True))
        services = config["services"]
        self.assertIn("rfd4-proteina", services)
        self.assertIn("openfold3", services)
        self.assertNotIn("boltz2", services)
        self.assertEqual(services["backend"]["environment"]["AEVOM_SELECTED_LOCAL_NIMS"], "1,0,1,0")
        for service in ("backend", "rfd4-proteina", "openfold3"):
            self.assertIn("default", services[service]["networks"])


    @unittest.skipUnless(shutil.which("docker"), "Docker Compose is unavailable")
    def test_msa_profile_and_network_are_opt_in(self):
        env = {**os.environ, "RFD4": "0", "BOLTZ2": "0", "OPENFOLD3": "0", "MSA_SEARCH": "1", "MSA_SEARCH_PROFILE": "custom-profile"}
        command = ["docker", "compose", "--env-file", "/dev/null", "-f", "docker-compose.yml",
                   "-f", "docker-compose.nims.yml", "--profile", "msa-search", "config", "--format", "json"]
        services = json.loads(subprocess.check_output(command, cwd=ROOT, env=env, text=True))["services"]
        self.assertEqual(services["backend"]["environment"]["AEVOM_SELECTED_LOCAL_NIMS"], "0,0,0,1")
        self.assertEqual(services["msa-search"]["environment"]["NIM_MODEL_PROFILE"], "custom-profile")
        self.assertIn("default", services["msa-search"]["networks"])
        self.assertEqual(services["backend"]["environment"]["AEVOM_MSA_LOCAL_PROFILE"], "custom-profile")


if __name__ == "__main__":
    unittest.main()
