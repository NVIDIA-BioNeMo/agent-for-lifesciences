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

"""Choosing between cuPotential and stock OpenMM, without the plugin (test_cupotential.py runs it)."""

import copy

import openmm
import pytest

from app import engine as engines
from app import platform as platform_module
from app import production
from app.defaults import ENGINE_ENV, load_defaults, resolve, resolve_production
from app.platform import build_simulation
from app.prep import prepare
from app.runner import degrees_of_freedom

# equilibrated and trp_cage_module are fixtures, used by name.
from .test_production import TINY_PRODUCTION, equilibrated, trp_cage_module  # noqa: F401


@pytest.fixture
def plugin(monkeypatch):
    """Make the plugin look absent, broken or present: plugin(error, installed)."""
    def set_state(error=None, installed=True):
        module = None if error else object()
        monkeypatch.setattr(engines, "_load", lambda: (module, error, installed))
    return set_state


@pytest.fixture
def stock_cpu(trp_cage):
    """A make() that builds every engine and platform as a stock CPU Simulation, and records what it was asked."""
    prepared = prepare(trp_cage, resolve())
    asked = []

    def make(platform, properties, engine, fail=()):
        asked.append((platform.getName(), engine))
        if engine in fail or platform.getName() in fail:
            raise openmm.OpenMMException(f"{engine} on {platform.getName()} failed")
        integrator = openmm.LangevinMiddleIntegrator(300, 1, 0.002)
        return openmm.app.Simulation(prepared.topology, prepared.system, integrator,
                                     openmm.Platform.getPlatformByName("CPU"), {})

    make.asked = asked
    return make


def test_the_default_engine_is_auto_and_md_engine_replaces_it(monkeypatch):
    assert resolve().platform.engine == "auto"
    try:
        monkeypatch.setenv(ENGINE_ENV, "openmm")
        load_defaults.cache_clear()
        assert resolve().platform.engine == "openmm"
        assert resolve({"platform": {"engine": "cupotential"}}).platform.engine == "cupotential"
        monkeypatch.setenv(ENGINE_ENV, "gromacs")
        load_defaults.cache_clear()
        with pytest.raises(ValueError, match="MD_ENGINE='gromacs'"):
            resolve()
    finally:
        monkeypatch.delenv(ENGINE_ENV)
        load_defaults.cache_clear()


def test_ineligible_names_what_rules_cupotential_out():
    assert engines.ineligible(resolve()) is None
    assert "implicit" in engines.ineligible(resolve({"solvent": {"model": "implicit"}}))
    assert "0.0001" in engines.ineligible(resolve({"system": {"ewald_error_tolerance": 1e-4}}))
    assert "double" in engines.ineligible(resolve({"platform": {"precision": "double"}}))
    assert "CUDA" in engines.ineligible(resolve({"platform": {"preference": ["CPU"]}}))


def test_without_the_plugin_auto_is_stock_openmm_and_says_nothing(plugin, stock_cpu, monkeypatch):
    plugin("No module named 'nv_openmm_plugin'", installed=False)
    monkeypatch.setattr(platform_module, "available_platforms", lambda: ["CPU"])
    choice = build_simulation(stock_cpu, ["CPU"], "mixed", "auto")
    assert choice.engine == "openmm" and choice.warnings == []
    assert stock_cpu.asked == [("CPU", "openmm")]


def test_an_installed_plugin_that_does_not_load_is_a_warning(plugin, stock_cpu, monkeypatch):
    plugin("OSError: libcupo.so.0.3: cannot open shared object file")
    monkeypatch.setattr(platform_module, "available_platforms", lambda: ["CPU"])
    choice = build_simulation(stock_cpu, ["CPU"], "mixed", "auto")
    assert choice.engine == "openmm"
    assert [w["code"] for w in choice.warnings] == ["cupotential_fallback"]
    assert "libcupo" in choice.warnings[0]["message"]


def test_a_cupotential_context_failure_falls_back_to_stock_cuda(plugin, stock_cpu, monkeypatch):
    plugin()
    monkeypatch.setattr(platform_module, "available_platforms", lambda: ["CUDA", "CPU"])
    monkeypatch.setattr(openmm.Platform, "getPlatformByName",
                        staticmethod(lambda name, real=openmm.Platform.getPlatformByName: real("CPU")))

    def make(platform, properties, engine):
        return stock_cpu(platform, properties, engine, fail=("cupotential",))

    choice = build_simulation(make, ["CUDA", "CPU"], "mixed", "auto")
    assert choice.engine == "openmm" and choice.platform == "CUDA"
    assert [w["code"] for w in choice.warnings] == ["cupotential_fallback"]
    assert [engine for _, engine in stock_cpu.asked] == ["cupotential", "openmm"]


def test_parameters_that_rule_cupotential_out_are_not_a_warning(plugin, stock_cpu, monkeypatch):
    plugin()
    monkeypatch.setattr(platform_module, "available_platforms", lambda: ["CPU"])
    choice = build_simulation(stock_cpu, ["CPU"], "mixed", "auto", ineligible="implicit solvent")
    assert choice.engine == "openmm" and choice.warnings == []
    assert stock_cpu.asked == [("CPU", "openmm")]


def test_asking_for_cupotential_fails_instead_of_falling_back(plugin, stock_cpu, monkeypatch):
    plugin("No module named 'nv_openmm_plugin'", installed=False)
    monkeypatch.setattr(platform_module, "available_platforms", lambda: ["CPU"])
    with pytest.raises(RuntimeError, match="platform.engine is cupotential"):
        build_simulation(stock_cpu, ["CPU"], "mixed", "cupotential")
    assert stock_cpu.asked == []


def test_openmm_never_tries_cupotential(plugin, stock_cpu, monkeypatch):
    plugin()
    monkeypatch.setattr(platform_module, "available_platforms", lambda: ["CPU"])
    assert build_simulation(stock_cpu, ["CPU"], "mixed", "openmm").engine == "openmm"
    assert stock_cpu.asked == [("CPU", "openmm")]


def test_the_integrator_s_own_com_removal_is_counted(trp_cage):
    system = prepare(trp_cage, resolve()).system
    with_remover = degrees_of_freedom(system)
    without = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    for i in reversed(range(without.getNumForces())):
        if isinstance(without.getForce(i), openmm.CMMotionRemover):
            without.removeForce(i)
    assert degrees_of_freedom(without) == with_remover + 3
    assert degrees_of_freedom(without, integrator_removes_com=True) == with_remover


def test_a_binary_checkpoint_is_loaded_only_by_the_engine_that_wrote_it(equilibrated, tmp_path):
    system_pdb, state_xml = equilibrated
    params = resolve_production(copy.deepcopy(TINY_PRODUCTION))
    first = tmp_path / "first"
    first.mkdir()
    points = []
    production.run_mdsm(system_pdb, state_xml, params, 5, first, lambda p: None, lambda w: None,
                        on_checkpoint=points.append)
    checkpoint = first / production.LOCAL_CHECKPOINT
    assert production.checkpoint_engine(checkpoint) == "openmm"

    def resume(written_by):
        """Resume at the final checkpoint, so nothing is run again and the checkpoint is not rewritten."""
        record = checkpoint.with_name(checkpoint.name + production.CHECKPOINT_ENGINE_SUFFIX)
        if written_by is None:
            record.unlink(missing_ok=True)
        else:
            record.write_text(written_by)
        warnings = []
        point = production.ResumePoint(chunk=3, step=points[-1]["step"],
                                       state_xml=(first / production.LOCAL_STATE).read_text(), checkpoint=checkpoint)
        production.run_mdsm(system_pdb, state_xml, params, 5, first, lambda p: None, warnings.append, resume=point)
        return [w for w in warnings if w["code"] == "checkpoint_not_loaded"]

    assert resume("openmm") == []
    [refused] = resume("cupotential")
    assert "written by cupotential" in refused["message"] and "this run is on openmm" in refused["message"]
    [unrecorded] = resume(None)
    assert "an engine it does not record" in unrecorded["message"]
